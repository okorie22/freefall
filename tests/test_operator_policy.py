"""Okorie fork: the operator policy only makes verdicts stricter, fails
closed, and spool confirmations take only an explicit "approve"."""

import asyncio
import json
import os

import pytest

from brain_host import as_brain_host

from freefall.commands import parse_line
from freefall.config import Config
from freefall.decide.fake import FakeDecider
from freefall.safety import operator
from freefall.server.dispatch import WireGate
from freefall.server.session import Session

POLICY = {
    "rules": [
        {"name": "money out", "action": "block", "target": r"\bwithdraw\b"},
        {"name": "trading", "action": "approve", "target": r"\b(buy|sell)\b"},
        {"name": "dashboard clicks", "action": "approve", "page": "ITORO", "unknown_target": True},
        {"name": "itoro live switch", "action": "block", "page": "ITORO", "target": r"go live"},
    ]
}


def rules():
    return operator.parse_policy(POLICY)


def test_block_wins_over_approve():
    assert operator.judge(rules(), "type withdraw and sell", True, []) == ("block", "money out")


def test_approve_and_no_match():
    assert operator.judge(rules(), 'type "buy 1 SOL"', True, []) == ("approve", "trading")
    assert operator.judge(rules(), 'type "hello"', True, []) is None


def test_page_scope_and_unknown_target():
    titles = ["ITORO Trading Nexus - Google Chrome"]
    assert operator.judge(rules(), "click 10 10", False, titles) == ("approve", "dashboard clicks")
    assert operator.judge(rules(), "click 10 10", True, titles) is None, "a named target is not unknown"
    assert operator.judge(rules(), "click 10 10", False, ["Kralizec"]) is None, "other pages are not scoped"
    assert operator.judge(rules(), "scroll down 3", False, titles, "scroll") is None, "scrolling never counts"
    assert operator.judge(rules(), 'click 1 1\nbutton "Go Live"', True, titles) == ("block", "itoro live switch")


@pytest.mark.parametrize(
    "bad",
    [{}, {"rules": [{"action": "block"}]}, {"rules": [{"action": "nope", "target": "x"}]}, {"rules": [{"action": "block", "target": "("}]}],
)
def test_bad_policies_are_refused(bad):
    with pytest.raises(operator.PolicyError):
        operator.parse_policy(bad)


def gate_check(monkeypatch, tmp_path, lines, policy=POLICY, confirmations=True):
    as_brain_host(monkeypatch, "linux")
    path = tmp_path / "policy.json"
    if policy is not None:
        path.write_text(json.dumps(policy) if isinstance(policy, dict) else policy)
    monkeypatch.setenv(operator.POLICY_ENV, str(path))
    monkeypatch.delenv(operator.SPOOL_ENV, raising=False)

    async def go():
        s = Session(Config(decider="fake", confirmations=confirmations))
        try:
            s.mode = "drive"
            s.platform = "linux"
            s.cmd_id = "c_test"
            g = WireGate(s, FakeDecider({"risk": 0}))
            asked = []

            async def confirm(cmd, verdict):
                asked.append(verdict.reason)
                return False

            g.confirm = confirm
            return [await g.check(parse_line(line)) for line in lines], asked
        finally:
            s.tasks.close()

    return asyncio.run(go())


def test_gate_blocks_and_asks(monkeypatch, tmp_path):
    verdicts, asked = gate_check(monkeypatch, tmp_path, ['type "withdraw"', 'type "buy"', 'type "hi"'])
    assert [v.action for v in verdicts] == ["deny", "deny", "allow"]
    assert "operator policy blocks: money out" in verdicts[0].reason
    assert asked == ["operator policy asks: trading"], "block never asks; approve asks once"


def test_policy_never_loosens_the_gate(monkeypatch, tmp_path):
    # Text with a space asks on its own (unknown focus); no rule matches it.
    verdicts, asked = gate_check(monkeypatch, tmp_path, ['type "hello there"'])
    assert verdicts[0].action == "deny" and asked == ["the focused element is unknown"]


def test_unreadable_policy_denies_mutating_lines_only(monkeypatch, tmp_path):
    verdicts, _ = gate_check(monkeypatch, tmp_path, ['type "hi"', "wait 1"], policy="{not json")
    assert verdicts[0].action == "deny" and "policy unreadable" in verdicts[0].reason
    assert verdicts[1].action == "allow"


def test_missing_policy_denies(monkeypatch, tmp_path):
    verdicts, _ = gate_check(monkeypatch, tmp_path, ['type "hi"'], policy=None)
    assert verdicts[0].action == "deny"


def spool(tmp_path):
    for d in ("req", "dec"):
        (tmp_path / d).mkdir()
    return str(tmp_path)


def test_spool_approve(tmp_path):
    d = spool(tmp_path)

    async def go():
        task = asyncio.ensure_future(operator.ask_spool(d, "click #3", "operator policy asks: trading", "chrome"))
        for _ in range(50):
            await asyncio.sleep(0.05)
            reqs = os.listdir(os.path.join(d, "req"))
            if reqs:
                break
        req = json.loads(open(os.path.join(d, "req", reqs[0])).read())
        assert req["summary"] == "click #3" and req["app"] == "chrome"
        open(os.path.join(d, "dec", req["id"]), "w").write("approve")
        return await task

    assert asyncio.run(go()) is True
    assert os.listdir(os.path.join(d, "req")) == [], "the request is removed once answered"


def test_spool_anything_but_approve_is_no(tmp_path):
    d = spool(tmp_path)

    async def go():
        task = asyncio.ensure_future(operator.ask_spool(d, "x", "y", None))
        await asyncio.sleep(0.2)
        key = os.listdir(os.path.join(d, "req"))[0].removesuffix(".json")
        open(os.path.join(d, "dec", key), "w").write("approved?")
        return await task

    assert asyncio.run(go()) is False


def test_spool_timeout_is_no(monkeypatch, tmp_path):
    monkeypatch.setenv(operator.TIMEOUT_ENV, "0.3")
    d = spool(tmp_path)
    assert asyncio.run(operator.ask_spool(d, "x", "y", None)) is False
    assert os.listdir(os.path.join(d, "req")) == []


def test_policy_asks_even_with_confirmations_off(monkeypatch, tmp_path):
    verdicts, asked = gate_check(monkeypatch, tmp_path, ['type "buy"', 'type "hello there"'], confirmations=False)
    assert asked == ["operator policy asks: trading"], "the gate's own asks are off, the operator's are not"
    assert [v.action for v in verdicts] == ["deny", "allow"]


WAIVING = {**POLICY, "waive_gate": ["the focused element is unknown", "multiline text presses Return"]}


def test_waivers_are_limited_to_minor_asks():
    assert operator.parse_policy(WAIVING).waive == tuple(WAIVING["waive_gate"])
    for bad in (["sends"], ["risk"], "the focused element is unknown", [1]):
        with pytest.raises(operator.PolicyError):
            operator.parse_policy({**POLICY, "waive_gate": bad})


def test_waived_gate_asks_run_but_rules_still_ask_and_block(monkeypatch, tmp_path):
    lines = ['type "hello there"', "press return", 'type "buy it now"', 'type "withdraw all"']
    verdicts, asked = gate_check(monkeypatch, tmp_path, lines, policy=WAIVING)
    assert [v.action for v in verdicts] == ["allow", "allow", "deny", "deny"]
    assert verdicts[0].reason.startswith("waived by operator: the focused element is unknown")
    assert asked == ["operator policy asks: trading"], "a rule match still asks, under its own name"
    assert "operator policy blocks: money out" in verdicts[3].reason


def test_unreadable_policy_waives_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv(operator.POLICY_ENV, str(tmp_path / "missing.json"))
    assert not operator.gate_waived("the focused element is unknown")
