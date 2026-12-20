"""A scripted reader for tests and for exercising the runner without a model.

Its answers come from a script, it records every call, and its
`identity()` says `kind: fake`, so a report produced with it can never be
mistaken for evidence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from skillpass.eval import registry
from skillpass.models.base import FAKE_FAMILY, IDENTITY_KEYS, ReaderBase, ReaderError

DEFAULT = "default"
"""The script key whose answer is given when no other key matches."""

NONE = "none"
"""The value of every identity field that names something a fake does not have."""

CARD_MARK = "<card>"
"""What stands in the prompt where an injected tensor was spliced, in a recorded call."""


@dataclass(frozen=True)
class Call:
    """One `read` or `read_embeds`, as the fake received it.

    `card` is the injected tensor's shape, or `None` on the token path; the
    prompt of an injected call carries `CARD_MARK` where the tensor went.
    """

    prompt: str
    max_new_tokens: int
    card: tuple[int, ...] | None = None


class FakeReader(ReaderBase):
    """Answers from a script mapping prompt substrings to answers.

    The first key, in the script's insertion order, that is a substring of
    the prompt gives the answer; `DEFAULT` is never matched as a substring
    and answers when nothing else does. A script without it is refused, so
    every prompt has an answer.
    """

    def __init__(self, entry: registry.Reader, script: Mapping[str, str] | None) -> None:
        if entry.family != FAKE_FAMILY:
            raise ReaderError(entry.reader_id, f"a fake reader needs family {FAKE_FAMILY!r}")
        if script is None or DEFAULT not in script:
            raise ReaderError(entry.reader_id, f"a fake reader's script needs a {DEFAULT!r} answer")
        super().__init__()
        self.entry = entry
        self.script = dict(script)
        self.calls: list[Call] = []

    def read_embeds(self, card, prompt: str, skill_text: str, *, max_new_tokens: int) -> str:
        """The scripted answer for the prompt with the skill text replaced by `CARD_MARK`,
        recording the card's shape."""
        import numpy as np

        shape = tuple(np.asarray(card).shape)
        before, after = prompt.split(skill_text, 1) if skill_text in prompt else (prompt, "")
        return self._answer(before + CARD_MARK + after, max_new_tokens, shape)

    def read(self, prompt: str, *, max_new_tokens: int) -> str:
        return self._answer(prompt, max_new_tokens, None)

    def _answer(self, prompt: str, max_new_tokens: int, card: tuple[int, ...] | None) -> str:
        self.calls.append(Call(prompt=prompt, max_new_tokens=max_new_tokens, card=card))
        self.last_finish_reason = "stop"
        for key, answer in self.script.items():
            if key != DEFAULT and key in prompt:
                return answer
        return self.script[DEFAULT]

    def identity(self) -> dict[str, str]:
        identity = dict.fromkeys(IDENTITY_KEYS, NONE)
        identity.update(reader_id=self.entry.reader_id, family=FAKE_FAMILY, kind="fake")
        return identity
