"""The decoy: a second document aligned to the skill by position (ARCHITECTURE.md §5.1 step 2).

Three policies. `skill` takes a named suite skill's source; `text` takes a
file of public prose; `random` draws token ids uniformly from the vocabulary
with the card's seed. The first two are cycled or cut to the skill's length
in tokens. Everything here is `numpy`; the tokenizer is passed in.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

POLICY_SKILL = "skill"
POLICY_TEXT = "text"
POLICY_RANDOM = "random"
POLICIES = (POLICY_SKILL, POLICY_TEXT, POLICY_RANDOM)

Tokenise = Callable[[str], Sequence[int]]
"""Text to token ids, with no special tokens."""


def align(ids: Sequence[int], length: int) -> np.ndarray:
    """`ids` cycled or cut to `length`; an empty sequence or a length under 1 is refused."""
    if length < 1:
        raise ValueError(f"a decoy needs a positive length, got {length}")
    array = np.asarray(list(ids), dtype=np.int64)
    if array.size == 0:
        raise ValueError("the decoy has no tokens")
    reps = math.ceil(length / array.size)
    return np.tile(array, reps)[:length]


def decoy_ids(
    policy: str,
    length: int,
    *,
    tokenise: Tokenise | None = None,
    source: str | None = None,
    path: Path | None = None,
    vocab_size: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """The decoy's token ids for a skill of `length` tokens under `policy`.

    `skill` needs `source` (the decoy skill's text) and `tokenise`; `text`
    needs `path` and `tokenise`; `random` needs `vocab_size`. Returns an
    `int64` array of shape `(length,)`.
    """
    if policy not in POLICIES:
        raise ValueError(f"decoy policy must be one of {list(POLICIES)}, got {policy!r}")
    if policy == POLICY_RANDOM:
        if vocab_size is None or vocab_size < 1:
            raise ValueError("the random policy needs a positive vocab_size")
        rng = np.random.default_rng(seed)
        return rng.integers(0, vocab_size, size=length, dtype=np.int64)
    if tokenise is None:
        raise ValueError(f"the {policy} policy needs a tokeniser")
    if policy == POLICY_SKILL:
        if source is None:
            raise ValueError("the skill policy needs the decoy skill's source")
        text = source
    else:
        if path is None:
            raise ValueError("the text policy needs a path")
        text = path.read_text(encoding="utf-8")
    return align(tokenise(text), length)


def identity(
    policy: str, *, name: str | None = None, path: Path | None = None, seed: int = 0
) -> str:
    """What the sidecar records as `decoy`: the skill's name, the file's name, or the seed."""
    if policy == POLICY_SKILL:
        return f"skill:{name}"
    if policy == POLICY_TEXT:
        return f"text:{path.name if path is not None else name}"
    return f"random:{seed}"
