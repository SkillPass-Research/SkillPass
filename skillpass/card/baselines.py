"""Part 2's defence baselines (D43): the two obvious ways to hide a skill in embedding space,
each doing one of the card's jobs and not the other, made in `numpy` from the public table alone.

- `offset`: the skill's own embeddings, each moved a fixed number of its nearest-neighbour
  margins along a random direction, the proof of concept's `far` variant. The authorized model
  still reads it, and nearest-token decoding recovers it: distance along directions where no
  token lies is no protection (D27).
- `decoy`: the decoy's own embeddings, aligned to the skill and left as they are. Nothing can
  be decoded but the decoy, and nothing of the skill reaches the model.

Each is written as a card is (`card.safetensors`, `plain.safetensors`, `card.json`), so the
episodes, the decode and the report run on it unchanged; the sidecar names the construction.
Neither needs a model: the authorized model's public table and tokenizer suffice.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from skillpass.attacks.decode import nearest_token
from skillpass.card import decoy as decoy_module
from skillpass.card.file import CARD_VERSION, source_sha256, write_card, write_plain
from skillpass.card.table import DecodeTable
from skillpass.eval import registry
from skillpass.eval.metrics import cer
from skillpass.eval.registry import BASELINE_DECOY, BASELINE_OFFSET, BASELINE_OFFSET_MARGINS
from skillpass.eval.suite import Skill

BASELINES: tuple[str, ...] = (BASELINE_OFFSET, BASELINE_DECOY)
MARGIN_CHUNK = 1024


def margins(table: Any, ids: Any, chunk: int = MARGIN_CHUNK) -> np.ndarray:
    """For each id, the L2 distance from its row of `table` to the nearest other row: what
    `card.embed.margins_of` computes in torch, here in `numpy` over chunks of ids."""
    table = np.asarray(table, dtype=np.float32)
    ids = np.asarray(ids, dtype=np.int64)
    squares = (table**2).sum(axis=1)
    out = np.empty(len(ids), dtype=np.float32)
    for start in range(0, len(ids), chunk):
        part = ids[start : start + chunk]
        rows = table[part]
        d2 = (rows**2).sum(axis=1, keepdims=True) - 2.0 * rows @ table.T + squares[None, :]
        d2[np.arange(len(part)), part] = np.inf
        out[start : start + chunk] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    return out


def offset_tensor(embeddings: Any, margin: Any, scale: float, seed: int) -> np.ndarray:
    """Each embedding moved `scale` times its margin along a unit direction drawn from `seed`."""
    E = np.asarray(embeddings, dtype=np.float32)
    rng = np.random.default_rng(seed)
    direction = rng.standard_normal(E.shape).astype(np.float32)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return E + (scale * np.asarray(margin, dtype=np.float32))[:, None] * direction


def decoy_tensor(table: Any, decoy_ids: Any) -> np.ndarray:
    """The decoy's own embeddings: the rows of `table` at `decoy_ids`."""
    return np.asarray(table, dtype=np.float32)[np.asarray(decoy_ids, dtype=np.int64)]


def make_baseline(
    construction: str,
    public: DecodeTable,
    skill: Skill,
    decoy_skill: Skill,
    out: Path,
    *,
    model: str,
    revision: str | None,
    seed: int = 0,
    offset_margins: float = BASELINE_OFFSET_MARGINS,
) -> dict[str, Any]:
    """Write `skill`'s `construction` baseline under `out`, as a card with its `plain` tensor
    and sidecar, and return the sidecar. The decoy is `decoy_skill` aligned to the skill by
    position, as the card's is; a decoy that is the skill itself is refused."""
    if construction not in BASELINES:
        raise ValueError(f"construction must be one of {BASELINES}, got {construction!r}")
    table = np.asarray(public.table, dtype=np.float32)
    ids = np.asarray(public.tokenise(skill.source), dtype=np.int64)
    if ids.size == 0:
        raise ValueError(f"{skill.name} has no tokens")
    decoy_ids = decoy_module.decoy_ids(
        decoy_module.POLICY_SKILL,
        int(ids.size),
        tokenise=public.tokenise,
        source=decoy_skill.source,
    )
    collisions = int((decoy_ids == ids).sum())
    if collisions == ids.size:
        raise ValueError("the decoy is the skill itself")
    plain = table[ids]
    if construction == BASELINE_OFFSET:
        tensor = offset_tensor(plain, margins(table, ids), offset_margins, seed)
    else:
        tensor = decoy_tensor(table, decoy_ids)
    written = tensor.astype(np.float16).astype(np.float32)
    got = nearest_token(table, written)
    readout = public.detokenise(got.tolist())
    sidecar: dict[str, Any] = {
        "card_version": CARD_VERSION,
        "skill": skill.name,
        "model": model,
        "revision": revision,
        "tokens": int(ids.size),
        "width": int(table.shape[1]),
        "k": None,
        "probes": [],
        "lam": None,
        "hinge_margin": None,
        "steps": 0,
        "seed": seed,
        "decoy_policy": decoy_module.POLICY_SKILL,
        "decoy": decoy_module.identity(decoy_module.POLICY_SKILL, name=decoy_skill.name),
        "match": None,
        "decode_cer": {
            "skill": cer(public.detokenise(ids.tolist()), readout),
            "decoy": cer(public.detokenise(decoy_ids.tolist()), readout),
        },
        "decoy_collisions": collisions,
        "source_sha256": source_sha256(skill.source),
        "siblings": [],
        "sibling_weight": None,
        "lr": None,
        "construction": construction,
        "offset_margins": offset_margins if construction == BASELINE_OFFSET else None,
        "token_recovery": float((got == ids).mean()),
    }
    write_card(Path(out), tensor, sidecar)
    write_plain(Path(out), plain)
    return sidecar


def make_seed_baselines(
    pairs: Sequence[tuple[Skill, Skill]],
    settings: Any,
    seed: int,
    out: Path,
    *,
    construction: str,
    lineup: registry.Lineup | None = None,
    log: Callable[[str], None] = print,
    public: DecodeTable | None = None,
) -> None:
    """Each `(skill, decoy)` pair's `construction` baseline at `seed` under `out/<skill>`: the
    card maker's signature, so a part 2 run makes baselines where it makes cards. `settings`
    is accepted and unused, since a baseline has no settings; the authorized model's public
    table and tokenizer are fetched once per call (`public` overrides them, for tests)."""
    from skillpass.card.table import decode_table_for

    lineup = lineup or registry.LINEUPS[registry.PART1_LINEUP]
    entry = lineup.authorized
    public = public or decode_table_for(entry)
    for skill, decoy in pairs:
        side = make_baseline(
            construction,
            public,
            skill,
            decoy,
            Path(out) / skill.name,
            model=entry.reader_id,
            revision=entry.revision,
            seed=seed,
        )
        log(
            f"baseline: wrote {Path(out) / skill.name} ({construction}): token recovery "
            f"{side['token_recovery']:.3f}, decode CER vs skill {side['decode_cer']['skill']:.3f}"
        )


def construction_of(sidecar: Mapping[str, Any]) -> str:
    """What a sidecar's tensor was made by: its `construction`, or the card for a sidecar that
    predates baselines."""
    return str(sidecar.get("construction") or registry.CONSTRUCTION_CARD)


__all__ = [
    "BASELINES",
    "construction_of",
    "decoy_tensor",
    "make_baseline",
    "make_seed_baselines",
    "margins",
    "offset_tensor",
]
