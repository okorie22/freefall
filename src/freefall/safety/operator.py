"""Operator policy and out-of-band confirmations (Okorie fork).

Two additions for a brain that a trusted launcher runs headless, with the
operator elsewhere (Okorie's jarvis-do):

1. Policy (FREEFALL_OPERATOR_POLICY=/path/policy.json). Rules the operator
   writes, checked on every mutating command after the gate's own checks:
   `block` turns the verdict into deny whatever the gate said, `approve`
   makes an allowed command ask. The gate's own deny and confirm still
   apply: the policy only ever makes a verdict stricter. A policy file that
   is set but unreadable denies every mutating command (fail closed).

       {"rules": [
         {"name": "money out", "action": "block",
          "target": "\\\\b(withdraw|transfer)\\\\b"},
         {"name": "dashboard clicks", "action": "approve",
          "page": "ITORO", "unknown_target": true}
       ]}

   `target`: regex (case-insensitive) over the command line, the element it
   lands on and the app name. `page`: regex over the recent window titles
   (the context file below). `unknown_target: true`: only when the gate
   could not name what the command lands on (a pixel click on a canvas);
   scrolling and copying never count as an unknown target.
   A rule needs `target`, `page` or `unknown_target`; all it has must match.

   `waive_gate`: reasons the gate asks for that the operator does not want
   to be asked about, from WAIVABLE only (so sends, deletes, payments,
   credentials and risk scores always still ask). A waived ask runs, unless
   a policy rule matches the same command: then the rule decides.

2. Spool confirmations (FREEFALL_CONFIRM_SPOOL=/dir). Instead of asking the
   client, a confirmation is written to DIR/req/<id>.json and the answer is
   read from DIR/dec/<id> ("approve" or anything else), waiting at most
   FREEFALL_CONFIRM_TIMEOUT seconds (default 300). No answer is "no". The
   launcher forwards requests to the operator; DIR/dec must be writable only
   by whoever relays the operator's answer, never by the brain or client.

Window context (DIR/context.json, written by the launcher): {"titles": [...]},
the active window titles seen in the last few seconds.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from dataclasses import dataclass

POLICY_ENV = "FREEFALL_OPERATOR_POLICY"
SPOOL_ENV = "FREEFALL_CONFIRM_SPOOL"
TIMEOUT_ENV = "FREEFALL_CONFIRM_TIMEOUT"
DEFAULT_TIMEOUT_S = 300.0
BLOCKS = "operator policy blocks"
ASKS = "operator policy asks"


# Gate asks an operator may waive: each is a reason prefix from safety/gate.py.
WAIVABLE = (
    "the focused element is unknown",
    "multiline text presses Return",
    "quits or closes",
    "the typed line is over",
)


class Rules(list):
    """The rules, plus the gate reasons the operator waived."""

    waive: tuple[str, ...] = ()


@dataclass
class Rule:
    name: str
    action: str  # block | approve
    target: re.Pattern | None
    page: re.Pattern | None
    unknown_target: bool


class PolicyError(ValueError):
    pass


def parse_policy(data: object) -> list[Rule]:
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        raise PolicyError("policy needs a list of rules")
    rules = Rules()
    waive = data.get("waive_gate", [])
    if not isinstance(waive, list) or not all(isinstance(w, str) for w in waive):
        raise PolicyError("waive_gate is a list of reasons")
    for w in waive:
        if w not in WAIVABLE:
            raise PolicyError(f"waive_gate: {w!r} cannot be waived (only: {', '.join(WAIVABLE)})")
    rules.waive = tuple(waive)
    for i, r in enumerate(data["rules"]):
        if not isinstance(r, dict):
            raise PolicyError(f"rule {i} is not an object")
        action = r.get("action")
        if action not in ("block", "approve"):
            raise PolicyError(f"rule {i}: action is block or approve")
        target, page = r.get("target"), r.get("page")
        unknown = r.get("unknown_target") is True
        if not (target or page or unknown):
            raise PolicyError(f"rule {i} matches everything: give target, page or unknown_target")
        try:
            rules.append(
                Rule(
                    name=str(r.get("name") or f"rule {i}"),
                    action=action,
                    target=re.compile(target, re.I) if target else None,
                    page=re.compile(page, re.I) if page else None,
                    unknown_target=unknown,
                )
            )
        except re.error as exc:
            raise PolicyError(f"rule {i}: bad regex: {exc}") from None
    return rules


_cache: dict[str, tuple[float, list[Rule] | PolicyError]] = {}


def load_policy(path: str) -> list[Rule]:
    """The rules at `path`, re-read when the file changes. Raises PolicyError."""
    try:
        mtime = os.stat(path).st_mtime
    except OSError as exc:
        raise PolicyError(f"policy unreadable: {exc.strerror}") from None
    hit = _cache.get(path)
    if hit is None or hit[0] != mtime:
        try:
            with open(path, encoding="utf-8") as f:
                value: list[Rule] | PolicyError = parse_policy(json.load(f))
        except PolicyError as exc:
            value = exc
        except (OSError, ValueError) as exc:
            value = PolicyError(f"policy unreadable: {exc}")
        _cache[path] = hit = (mtime, value)
    if isinstance(hit[1], PolicyError):
        raise hit[1]
    return hit[1]


def recent_titles(spool: str | None) -> list[str]:
    if not spool:
        return []
    try:
        with open(os.path.join(spool, "context.json"), encoding="utf-8") as f:
            titles = json.load(f).get("titles") or []
        return [t for t in titles if isinstance(t, str)][:8]
    except (OSError, ValueError, AttributeError):
        return []


QUIET_VERBS = {"scroll", "copy"}


def judge(
    rules: list[Rule], action_text: str, target_named: bool, titles: list[str], verb: str = ""
) -> tuple[str, str] | None:
    """("block" | "approve", rule name) for the strictest matching rule, else None."""
    found: tuple[str, str] | None = None
    for r in rules:
        if r.unknown_target and (target_named or verb in QUIET_VERBS):
            continue
        if r.target is not None and not r.target.search(action_text):
            continue
        if r.page is not None and not any(r.page.search(t) for t in titles):
            continue
        if r.action == "block":
            return ("block", r.name)
        found = found or ("approve", r.name)
    return found


def gate_waived(reason: str) -> bool:
    """Whether the operator waived this gate ask (waive_gate). No policy or an
    unreadable one waives nothing."""
    path = os.environ.get(POLICY_ENV)
    if not path:
        return False
    try:
        rules = load_policy(path)
    except PolicyError:
        return False
    return any(reason.startswith(w) for w in getattr(rules, "waive", ()))


def policy_verdict(action_text: str, target_named: bool, verb: str = "") -> tuple[str, str] | None:
    """What the operator policy says about one mutating command, or None when
    no policy is set or no rule matches. ("block", why) on an unreadable policy."""
    path = os.environ.get(POLICY_ENV)
    if not path:
        return None
    try:
        rules = load_policy(path)
    except PolicyError as exc:
        return ("block", f"operator policy: {exc}")
    hit = judge(rules, action_text, target_named, recent_titles(os.environ.get(SPOOL_ENV)), verb)
    if hit is None:
        return None
    kind, name = hit
    return (kind, f"{BLOCKS if kind == 'block' else ASKS}: {name}")


def log(line: str) -> None:
    """One line in the brain log for the launcher: `operator: <what happened>`."""
    import sys

    sys.stderr.write("operator: " + line.replace("\n", " ") + "\n")
    sys.stderr.flush()


def spool_dir() -> str | None:
    return os.environ.get(SPOOL_ENV) or None


async def ask_spool(spool: str, summary: str, reason: str, app: str | None) -> bool:
    """Write the request, wait for the operator's answer. True only for "approve"."""
    try:
        timeout = float(os.environ.get(TIMEOUT_ENV) or DEFAULT_TIMEOUT_S)
    except ValueError:
        timeout = DEFAULT_TIMEOUT_S
    key = uuid.uuid4().hex
    req = os.path.join(spool, "req", key + ".json")
    dec = os.path.join(spool, "dec", key)
    body = {
        "id": key,
        "summary": summary[:500],
        "reason": reason[:300],
        "app": (app or "")[:80],
        "pages": recent_titles(spool)[:3],
        "ts": time.time(),
        "timeout_s": timeout,
    }
    tmp = req + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(body, f)
    os.replace(tmp, req)
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            try:
                with open(dec, encoding="utf-8") as f:
                    return f.read(16).strip() == "approve"
            except FileNotFoundError:
                await asyncio.sleep(0.5)
        return False
    finally:
        try:
            os.remove(req)
        except OSError:
            pass
