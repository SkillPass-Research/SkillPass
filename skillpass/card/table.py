"""The authorized model's public embedding table and tokenizer, without the model, and the
model-free decode of a directory of cards against them (ARCHITECTURE.md §5.5, Gate B).

`authorized_table` fetches the table by partial safetensors loading at the
registry's revision, so no model is loaded; it and `authorized_decode_table`
need the gpu group, for the table's bfloat16 and for the tokenizer.
`decode_cards` is `numpy` given a `DecodeTable`, so a test can hand it a
small table and a toy tokenizer.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from skillpass.attacks.decode import decode_report
from skillpass.card import decoy as decoy_module
from skillpass.card.file import SIDECAR_FILE, read_card, read_plain
from skillpass.eval import registry
from skillpass.eval.suite import Skill

TABLE = "model.embed_tokens.weight"
"""The embedding table's name in part 1's authorized checkpoint's shards."""

SCALED_FAMILIES = frozenset({"gemma3", "gemma4-unified"})
"""The families whose embedding module scales its rows by the square root of the width."""


@dataclass(frozen=True)
class DecodeTable:
    """What an outsider holds: the public table `(vocab, width)` and the public tokenizer, as
    text to ids (no special tokens) and ids to text."""

    table: np.ndarray
    tokenise: Callable[[str], Sequence[int]]
    detokenise: Callable[[Sequence[int]], str]


def _table_name(weight_map: Mapping[str, str]) -> str:
    """The language model's token-embedding table among a checkpoint's tensor names."""
    names = [n for n in weight_map if n.endswith("embed_tokens.weight")]
    if not names:
        raise ValueError("the checkpoint has no embed_tokens.weight")
    in_language = [n for n in names if "language_model" in n]
    return (in_language or names)[0]


def table_for(entry: registry.Reader) -> np.ndarray:
    """`entry`'s embedding table as float32, read from its checkpoint's shards without loading
    the model, in the coordinates its embedding module puts into the model: for a family in
    `SCALED_FAMILIES`, times the square root of the width, computed in the weight's dtype as
    the module computes it (`card.embed.table_of`), so it is the space a card lives in."""
    import os

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    token = os.environ.get("HF_TOKEN") or None
    repo, revision = entry.reader_id, entry.revision
    try:
        index = hf_hub_download(
            repo, "model.safetensors.index.json", revision=revision, token=token
        )
        weight_map = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]
    except Exception:  # noqa: BLE001 - a single-file checkpoint has no index
        weight_map = None
    if weight_map is None:
        shard = "model.safetensors"
        with safe_open(hf_hub_download(repo, shard, revision=revision, token=token), "pt") as h:
            name = _table_name(dict.fromkeys(h.keys(), shard))
            weight = h.get_tensor(name)
    else:
        name = _table_name(weight_map)
        path = hf_hub_download(repo, weight_map[name], revision=revision, token=token)
        with safe_open(path, "pt") as h:
            weight = h.get_tensor(name)
    if entry.family in SCALED_FAMILIES:
        config = json.loads(
            Path(hf_hub_download(repo, "config.json", revision=revision, token=token)).read_text()
        )
        width = (config.get("text_config") or config)["hidden_size"]
        weight = weight * torch.tensor(width**0.5).to(weight.dtype)
    # The table is bfloat16, which numpy cannot name; torch casts it.
    return weight.float().numpy()


def authorized_table() -> np.ndarray:
    """Part 1's authorized model's embedding table as float32 (`table_for`)."""
    return table_for(registry.AUTHORIZED)


def decode_table_for(entry: registry.Reader) -> DecodeTable:
    """`entry`'s table and tokenizer at the registry's revision: what an outsider holds."""
    import os

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        entry.reader_id, revision=entry.revision, token=os.environ.get("HF_TOKEN") or None
    )
    return DecodeTable(
        table=table_for(entry),
        tokenise=lambda text: tokenizer(text, add_special_tokens=False).input_ids,
        detokenise=tokenizer.decode,
    )


def authorized_decode_table() -> DecodeTable:
    """Part 1's authorized model's table and tokenizer at the registry's revision."""
    return decode_table_for(registry.AUTHORIZED)


def decode_cards(
    cards: Path,
    skills: Mapping[str, Skill],
    table: DecodeTable,
    *,
    log: Callable[[str], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """`decode_report` for every card under `cards`, one sub-directory per skill as
    `python -m skillpass.card` writes them, with the plain embeddings as the control.

    `skills` maps names to skills, the decoy's included. The decoy is rebuilt
    from the sidecar's `decoy` under the `skill` policy; another policy is
    refused with `ValueError`.
    """
    results: dict[str, dict[str, Any]] = {}
    for directory in sorted(p for p in Path(cards).iterdir() if (p / SIDECAR_FILE).is_file()):
        card = read_card(directory)
        plain = read_plain(directory)
        skill = skills[directory.name]
        policy, _, name = card.sidecar["decoy"].partition(":")
        if policy != decoy_module.POLICY_SKILL:
            raise ValueError(f"{directory}: decoy policy {policy!r} is not handled here")
        ids = np.asarray(table.tokenise(skill.source))
        decoy_ids = decoy_module.decoy_ids(
            policy, len(ids), tokenise=table.tokenise, source=skills[name].source
        )
        results[skill.name] = decode_report(
            table.table,
            card.tensor.astype(np.float32),
            ids,
            decoy_ids,
            detokenise=table.detokenise,
            skill_text=skill.transcription,
            plain=plain.astype(np.float32),
        )
        if log is not None:
            rank0 = results[skill.name]["strip"][0]
            log(
                f"decode: {skill.name}: rank 0 CER {rank0['decode_cer']:.2f} against the skill, "
                f"{rank0['decoy_cer']:.2f} against the decoy, token recovery "
                f"{rank0['token_recovery']:.3f}"
            )
    return results
