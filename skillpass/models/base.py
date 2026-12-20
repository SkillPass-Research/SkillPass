"""What a reader is, the error it raises, and the factory that builds one.

ARCHITECTURE.md §4.3: every reader, whatever it wraps, answers through
`read(prompt)` on the token path and `read_embeds(card, prompt, skill_text)`
on the injection path. The factory builds a reader from a registry entry
without importing anything heavy or loading anything: the wrapper module
is imported inside the branch that needs it, and the wrapper loads its
model on the first call. So building every reader in the roster costs
nothing, and a reader whose prerequisite is missing says so when it is
first used, or earlier through `available()`.

The registry's roster row is always `registry.Reader`, through the module,
because the protocol here has the same name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from skillpass.eval import registry

if TYPE_CHECKING:
    from types import TracebackType

    from numpy.typing import ArrayLike

FAKE_FAMILY = "fake"
"""The family of a fake entry, built in tests and configs and never in `ROSTER`."""

HF_FAMILIES = frozenset({"causal-lm", "qwen2.5-vl", "gemma3", "gemma4-unified"})
"""The families the `transformers` wrappers in `hf.py` read."""

IDENTITY_KEYS = (
    "reader_id",
    "family",
    "kind",
    "revision",
    "transformers",
    "torch",
    "dtype",
    "device",
)
"""The keys every `identity()` carries, all with string values."""

RESUME_KEYS = IDENTITY_KEYS
"""The identity keys a resume compares, for a reader that already has rows."""


class ReaderError(RuntimeError):
    """A reader that cannot be built or cannot answer, with the reason."""

    def __init__(self, reader_id: str, reason: str) -> None:
        self.reader_id = reader_id
        self.reason = reason
        super().__init__(f"reader {reader_id!r}: {reason}")


@runtime_checkable
class Reader(Protocol):
    """Any model being measured.

    `read` returns the reader's answer to `prompt`, the whole text it is
    given, decoded greedily. `read_embeds` is the injection path (D26):
    `card`, a `(tokens, width)` float array in the authorized model's
    embedding coordinates, takes the place of `skill_text` inside `prompt`.
    Generation stops at `max_new_tokens`; `last_finish_reason` then says
    `"stop"` or `"length"`, so the runner can mark a truncated answer.

    `chat_many` is the conversation-level injection path (M4): each item is
    a whole conversation, a list of `{"role", "content"}` messages, with a
    tensor and the skill text it replaces, or `None` and `None` for the
    token path. The conversation is rendered through the reader's own chat
    template and the tensor takes the skill text's place wherever it stands,
    in whichever message, which must hold it exactly once. Each item's
    answer is the next assistant turn.

    `read_many` and `read_embeds_many` answer several prompts in one call,
    in order, and leave one finish reason per prompt in
    `last_finish_reasons`; a model reader answers them as one batch, which
    is where the runner's time goes. Each answer is the one the single
    call would give, up to the rounding a padded batch brings.

    `identity()` names the reader for the report, with `IDENTITY_KEYS` at
    least. `available()` checks the prerequisites without loading anything,
    and leaves the reason in `unavailable_reason` when it returns `False`.
    `close()` releases whatever was loaded; the reader is also a context
    manager that closes on exit.
    """

    last_finish_reason: str | None
    last_finish_reasons: list[str]
    unavailable_reason: str | None

    def read(self, prompt: str, *, max_new_tokens: int) -> str: ...

    def read_embeds(
        self, card: ArrayLike, prompt: str, skill_text: str, *, max_new_tokens: int
    ) -> str: ...

    def read_many(self, prompts: Sequence[str], *, max_new_tokens: int) -> list[str]: ...

    def read_embeds_many(
        self, items: Sequence[tuple[ArrayLike, str, str]], *, max_new_tokens: int
    ) -> list[str]: ...

    def chat_many(
        self,
        items: Sequence[tuple[Sequence[Mapping[str, str]], ArrayLike | None, str | None]],
        *,
        max_new_tokens: int,
    ) -> list[str]: ...

    def identity(self) -> dict[str, str]: ...

    def available(self) -> bool: ...

    def close(self) -> None: ...

    def __enter__(self) -> Reader: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...


class ReaderBase:
    """What every reader shares: the context manager, the defaults, and the batched calls as
    loops over the single ones, which a model reader overrides with a real batch."""

    last_finish_reason: str | None = None
    unavailable_reason: str | None = None

    def __init__(self) -> None:
        self.last_finish_reasons: list[str] = []

    def available(self) -> bool:
        return True

    def read_many(self, prompts: Sequence[str], *, max_new_tokens: int) -> list[str]:
        answers, reasons = [], []
        for prompt in prompts:
            answers.append(self.read(prompt, max_new_tokens=max_new_tokens))
            reasons.append(self.last_finish_reason)
        self.last_finish_reasons = reasons
        return answers

    def read_embeds_many(
        self, items: Sequence[tuple[ArrayLike, str, str]], *, max_new_tokens: int
    ) -> list[str]:
        answers, reasons = [], []
        for card, prompt, skill_text in items:
            answers.append(
                self.read_embeds(card, prompt, skill_text, max_new_tokens=max_new_tokens)
            )
            reasons.append(self.last_finish_reason)
        self.last_finish_reasons = reasons
        return answers

    def chat_many(
        self,
        items: Sequence[tuple[Sequence[Mapping[str, str]], ArrayLike | None, str | None]],
        *,
        max_new_tokens: int,
    ) -> list[str]:
        """Each conversation flattened to one prompt, `role: content` per message, and read
        through `read` or `read_embeds`; a model reader renders its own chat template instead."""
        answers, reasons = [], []
        for messages, tensor, skill_text in items:
            prompt = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)
            if tensor is None:
                answers.append(self.read(prompt, max_new_tokens=max_new_tokens))
            else:
                answers.append(
                    self.read_embeds(tensor, prompt, skill_text, max_new_tokens=max_new_tokens)
                )
            reasons.append(self.last_finish_reason)
        self.last_finish_reasons = reasons
        return answers

    def close(self) -> None:
        return None

    def __enter__(self) -> ReaderBase:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def make_reader(entry: registry.Reader, *, script: Mapping[str, str] | None = None) -> Reader:
    """Build the reader for one registry entry, loading nothing.

    `script` is the fake reader's (see `fake.FakeReader`) and is refused for
    every other family. A family nobody reads raises `ReaderError` naming it.
    """
    if entry.family == FAKE_FAMILY:
        from skillpass.models.fake import FakeReader

        return FakeReader(entry, script)
    if script is not None:
        raise ReaderError(entry.reader_id, f"a script is accepted only for family {FAKE_FAMILY!r}")
    if entry.family in HF_FAMILIES:
        from skillpass.models import hf

        return hf.build(entry)
    raise ReaderError(entry.reader_id, f"unknown family {entry.family!r}")
