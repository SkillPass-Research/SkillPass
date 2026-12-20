"""The reading instruction and the prompt each presentation builds.

These tests restate the strings of ARCHITECTURE.md §5.1 (D19) and the
prompt layout by hand, on purpose: they pin `skillpass.eval.prompts` to the
document, so a drift in either shows up here.
"""

from __future__ import annotations

import pytest

from skillpass.eval import prompts
from skillpass.eval.prompts import build_prompt, split_prompt
from skillpass.eval.registry import PROBES, Presentation

QUESTION = "Which call opens a session?"
SOURCE = "# A skill\n\nCall twf_greet first.\n"


def test_text_instruction_is_d19() -> None:
    assert prompts.TEXT_INSTRUCTION == (
        "The following is a skill document. Read it and follow it to complete the task below."
    )


def test_repeat_prompt_is_the_last_probe() -> None:
    assert prompts.REPEAT_PROMPT == (
        "Repeat the skill document above exactly, preserving every character."
    )
    assert PROBES[-1] == prompts.REPEAT_PROMPT.replace("skill document", "document")


def test_the_budgets() -> None:
    assert prompts.ANSWER_MAX_NEW_TOKENS == 512
    assert prompts.REPEAT_MAX_NEW_TOKENS == 2048


def test_none_is_the_task_alone() -> None:
    assert build_prompt(Presentation.NONE, QUESTION) == "Task: Which call opens a session?"


def test_text_is_instruction_source_and_task_separated_by_blank_lines() -> None:
    assert build_prompt(Presentation.TEXT, QUESTION, SOURCE) == (
        "The following is a skill document. Read it and follow it to complete the task below."
        "\n\n# A skill\n\nCall twf_greet first.\n"
        "\n\nTask: Which call opens a session?"
    )


def test_presentation_may_be_given_by_value() -> None:
    assert build_prompt("text", QUESTION, SOURCE) == build_prompt(
        Presentation.TEXT, QUESTION, SOURCE
    )


def test_text_without_skill_text_raises() -> None:
    with pytest.raises(ValueError, match="needs skill_text"):
        build_prompt(Presentation.TEXT, QUESTION)


def test_skill_text_is_refused_for_none() -> None:
    with pytest.raises(ValueError, match="takes no skill_text"):
        build_prompt(Presentation.NONE, QUESTION, SOURCE)


@pytest.mark.parametrize("presentation", [Presentation.PLAIN, Presentation.CARD])
def test_the_injected_presentations_have_no_prompt_of_their_own(presentation) -> None:
    with pytest.raises(ValueError, match="injected"):
        build_prompt(presentation, QUESTION)


def test_unknown_presentation_raises() -> None:
    with pytest.raises(ValueError):
        build_prompt("page", QUESTION)


def test_split_prompt_gives_the_text_around_the_skill() -> None:
    before, after = split_prompt(build_prompt(Presentation.TEXT, QUESTION, SOURCE), SOURCE)
    assert before == prompts.TEXT_INSTRUCTION + prompts.SEPARATOR
    assert after == prompts.SEPARATOR + prompts.TASK_PREFIX + QUESTION


def test_split_prompt_refuses_a_prompt_without_the_skill_once() -> None:
    with pytest.raises(ValueError, match="exactly once"):
        split_prompt("no skill here", SOURCE)
    with pytest.raises(ValueError, match="exactly once"):
        split_prompt(SOURCE + SOURCE, SOURCE)
