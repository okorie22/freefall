"""Okorie fork: a task that only asks for information is done when the
answer gives it (answer_given), not when the screen shows a change."""

import asyncio

from test_brain import make

from freefall.decide.fake import FakeDecider


def run(scripts, answers, **cfg):
    decider = FakeDecider({"risk": 0, **answers})
    brain, provider, backend, _ = make(scripts, decider=decider, app_response_timeout_s=0.05, **cfg)
    brain.cfg.dry_run = False
    result = asyncio.run(brain.run("Read the page and tell me the 3 biggest events"))
    asked = [q for c in decider.calls for q in c["questions"]]
    return result, asked, provider


def test_answer_ends_an_information_task_without_step_done():
    result, asked, _ = run(
        ["scroll down 3\n", 'say "1. A 2. B 3. C"\ndone "reported the three"\n'],
        {"information_only": 0.9, "answer_given": 0.9, "step_done": 0.0},
    )
    assert result.status == "done" and result.summary == "reported the three"
    assert "answer_given" in asked and "step_done" not in asked, "no early or final step_done"


def test_an_answer_that_does_not_answer_gets_another_turn_then_unverified():
    result, _, provider = run(
        ['say "I could not see it"\ndone "x"\n', 'say "still nothing"\ndone "y"\n'],
        {"information_only": 0.9, "answer_given": 0.1},
        max_turns=2,
    )
    assert len(provider.calls) == 2
    assert "The answer does not yet give" in "\n".join(str(m.content) for m in provider.calls[1]["messages"])
    assert result.status == "unverified" and "answer_given p=0.10" in result.error


def test_tasks_that_change_things_still_use_step_done():
    result, asked, _ = run(['click 10 10\ndone "clicked"\n'], {"information_only": 0.1, "step_done": 0.9})
    assert "step_done" in asked and "answer_given" not in asked
    assert result.status == "done"


def test_undecided_classification_is_not_information_only():
    # The offline and test deciders answer 0.5 to a question they do not know.
    _, asked, _ = run(['click 10 10\ndone "clicked"\n'], {"step_done": 0.9})
    assert "step_done" in asked and "answer_given" not in asked
