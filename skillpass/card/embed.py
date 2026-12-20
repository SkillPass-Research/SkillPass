"""A skill as the authorized model's token ids and embeddings, and each token's nearest-neighbour
margin (ARCHITECTURE.md §5.1 step 1). Needs the loaded model, so it imports `torch` when called."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

NEAREST_CHUNK = 8192


@dataclass(frozen=True)
class Embedded:
    """A skill's ids `(s,)`, its embeddings `(s, d)` in float32, and each token's margin `(s,)`."""

    ids: np.ndarray
    embeddings: np.ndarray
    margins: np.ndarray


def margins_of(table: Any, ids: Any, chunk: int = NEAREST_CHUNK) -> Any:
    """For each id, the L2 distance from its row of `table` to the nearest other row.

    `table` is a float `torch` tensor `(vocab, d)` and `ids` a long tensor
    `(s,)`; the result is a float tensor `(s,)` on the table's device. Works
    in chunks of ids so the full distance matrix is never held.
    """
    import torch

    table_sq = (table**2).sum(dim=1)
    out = torch.empty(len(ids), device=table.device, dtype=table.dtype)
    for start in range(0, len(ids), chunk):
        part = ids[start : start + chunk]
        e = table[part]
        d2 = (e**2).sum(dim=1, keepdim=True) - 2 * e @ table.T + table_sq[None, :]
        d2[torch.arange(len(part), device=table.device), part] = float("inf")
        out[start : start + chunk] = d2.min(dim=1).values.clamp_min(0).sqrt()
    return out


def nearest_ids(table: Any, vectors: Any, chunk: int = NEAREST_CHUNK) -> Any:
    """For each row of `vectors` `(s, d)`, the id of the nearest row of `table` `(vocab, d)` in
    L2: the nearest-token decode. Both are float `torch` tensors on one device; works in chunks
    of vectors."""
    import torch

    table_sq = (table**2).sum(dim=1)
    out = torch.empty(len(vectors), device=table.device, dtype=torch.long)
    for start in range(0, len(vectors), chunk):
        v = vectors[start : start + chunk]
        out[start : start + chunk] = (table_sq[None, :] - 2 * v @ table.T).argmin(dim=1)
    return out


def table_of(embedding: Any) -> Any:
    """The rows the embedding module puts into the model, as float32: its weight, times the
    scale a Gemma embedding applies in its forward (computed in the weight's dtype, as the
    module does), so a tensor in these coordinates is what the token path's embeddings are.
    Every other family has no scale and gets its weight."""
    scale = getattr(embedding, "embed_scale", None)
    weight = embedding.weight.detach()
    if scale is None:
        return weight.float()
    return (weight * scale.to(weight.dtype)).float()


def embed_skill(tokenizer: Any, embedding: Any, source: str) -> Embedded:
    """`source` under `tokenizer` (no special tokens) through `embedding`, with margins.

    `embedding` is the model's input embedding module; its weight is the
    table. Returned as `numpy` on the CPU.
    """
    import torch

    ids = tokenizer(source, add_special_tokens=False, return_tensors="pt").input_ids[0]
    device = embedding.weight.device
    ids = ids.to(device)
    with torch.no_grad():
        table = table_of(embedding)
        vectors = table[ids]
        margins = margins_of(table, ids)
    return Embedded(
        ids=ids.cpu().numpy().astype(np.int64),
        embeddings=vectors.cpu().numpy().astype(np.float32),
        margins=margins.cpu().numpy().astype(np.float32),
    )
