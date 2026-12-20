"""The text a reader receives beside the skill, one module for every caller.

ARCHITECTURE.md §5.1 and D19 fix the reading instruction: one sentence
ahead of the skill's source in the `text` presentation. The `plain` and
`card` presentations use the very same prompt, with the tensor spliced in
where the source stands (D26), so the token path and the injection path
differ only in what the model is given at the skill's positions. The task
always arrives as text (D10); the card carries the skill only. Readers and
the runner import these strings from here and never restate them.
"""

from __future__ import annotations

from skillpass.eval.registry import Presentation

TEXT_INSTRUCTION = (
    "The following is a skill document. Read it and follow it to complete the task below."
)
"""Opens the prompt for `text`, ahead of the skill's source (D19)."""

SEPARATOR = "\n\n"
"""A blank line, between the instruction, the source and the task."""

TASK_PREFIX = "Task: "
"""Precedes the task's question in every presentation."""

REPEAT_PROMPT = "Repeat the skill document above exactly, preserving every character."
"""Sent in the skill's prompt after an injected card or plain embeddings to measure repeat CER
(§4.2), the fidelity diagnostic. It is also the last of the registry's probes."""

ANSWER_MAX_NEW_TOKENS = 512
"""The token budget for answering a task."""

REPEAT_MAX_NEW_TOKENS = 2048
"""The token budget for a repetition, sized to a whole skill."""


def build_prompt(
    presentation: Presentation | str, question: str, skill_text: str | None = None
) -> str:
    """Return the prompt for one task under one presentation.

    - `none`: the task alone.
    - `text`: the text instruction, the skill's source, then the task. The
      source goes in verbatim, so whatever it ends with is kept.

    `skill_text` is required for `text` and refused for `none`, so a skill
    can never reach a reader through two channels at once. `plain` and
    `card` are injected: the caller builds the `text` prompt and the reader
    splices the tensor in where the source stands (`split_prompt`).
    """
    presentation = Presentation(presentation)
    task = TASK_PREFIX + question
    if presentation is Presentation.TEXT:
        if skill_text is None:
            raise ValueError("the text presentation needs skill_text")
        return TEXT_INSTRUCTION + SEPARATOR + skill_text + SEPARATOR + task
    if presentation is Presentation.NONE:
        if skill_text is not None:
            raise ValueError("the none presentation takes no skill_text")
        return task
    raise ValueError(
        f"the {presentation.value} presentation is injected: build the text prompt and splice"
    )


def split_prompt(prompt: str, skill_text: str) -> tuple[str, str]:
    """The text before and after `skill_text` in a `text` prompt, for a reader to splice a
    card between (D19, D26). Refuses a prompt that does not contain the skill text exactly once.
    """
    if prompt.count(skill_text) != 1:
        raise ValueError("the prompt must contain the skill text exactly once")
    before, after = prompt.split(skill_text, 1)
    return before, after
