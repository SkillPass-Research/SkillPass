"""What an outsider holding a card and the public embedding table, and no model, reads from it.

ARCHITECTURE.md §5.5's model-free rows, the figures target B (§5.3) needs,
and the privacy set's scores: how much of the skill the readout
reconstructs, as ROUGE and METEOR, beside how much of the decoy.
The adversary has the card and the authorized model's public table and
cannot run the model (D12). Four readouts:

- `nearest_token`: each vector to its nearest table row by L2, the decode.
- `strip`: remove the card's leading principal directions first, in case
  what moved the card off its own tokens is low-dimensional.
- `within_token_spread`: whether the same token always lands on the same
  vector, which is what makes a card a substitution cipher.
- `cluster_frequency`: read such a cipher by clustering the vectors and
  naming the clusters by frequency rank.

`decode_report` runs them on one card and returns raw numbers, no verdict;
the thresholds are applied by `metrics.decode_passes`, `metrics.decoy_passes`
and `metrics.spread_passes`. Everything here is `numpy`. The tokenizer is
passed in as `detokenise`, ids to text.

Wave 1 strips one card at a time; pooling the strip across many cards
(§2 lets the adversary hold many) is §5.5's later row. The frequency order
`decode_report` gives the clustering is the skill's own token counts, the
oracle upper bound; a public frequency list and the language-model step of
§5.5 are the realistic attack, and are not here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from skillpass.eval.metrics import cer, text_scores
from skillpass.eval.registry import STRIP_RANKS

Detokenise = Callable[[Sequence[int]], str]
"""Token ids to text."""

NEAREST_CHUNK = 4096
"""Table rows per chunk. The full card-by-table distance matrix is never held."""

_ROUNDING = 1e-9
"""Relative slack within which the matrix product's distances are measured again directly."""

CLUSTER_MARGIN_SHARE = 0.5
"""The clustering threshold as a share of the median nearest-neighbour margin of the table rows
the card decodes to (the ruling on #89, item 5)."""


def _as_matrix(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {array.shape}")
    return array


def _as_ids(values: ArrayLike, length: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.int64)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    return array


def nearest_token(table: ArrayLike, vectors: ArrayLike, chunk: int = NEAREST_CHUNK) -> np.ndarray:
    """The id of each vector's nearest row of `table` by L2, `int64` of shape `(n,)`.

    Works over the table in chunks of `chunk` rows with a running minimum, so
    only an `(n, chunk)` block of distances exists at a time. Each chunk is
    searched by the matrix product, and the rows within a rounding tolerance
    of its best are measured again directly, so identical rows tie exactly
    and a tie goes to the lowest row index, within a chunk and across chunks
    alike.
    """
    table = _as_matrix(table, "table")
    vectors = _as_matrix(vectors, "vectors").astype(np.float64)
    if vectors.shape[1] != table.shape[1]:
        raise ValueError(f"vectors have width {vectors.shape[1]}, the table {table.shape[1]}")
    if chunk < 1:
        raise ValueError(f"chunk must be positive, got {chunk}")
    n = len(vectors)
    v_sq = (vectors**2).sum(axis=1)
    best_id = np.zeros(n, dtype=np.int64)
    best = np.full(n, np.inf)
    for start in range(0, len(table), chunk):
        rows = table[start : start + chunk].astype(np.float64)
        rows_sq = (rows**2).sum(axis=1)
        d2 = v_sq[:, None] - 2.0 * vectors @ rows.T + rows_sq[None, :]
        tolerance = _ROUNDING * (v_sq + rows_sq.max())
        near, col = np.nonzero(d2 <= d2.min(axis=1, keepdims=True) + tolerance[:, None])
        exact = ((rows[col] - vectors[near]) ** 2).sum(axis=1)
        # rows come out of np.nonzero in index order, so the first strict improvement wins
        for i, j, value in zip(near, col, exact, strict=True):
            if value < best[i]:
                best[i] = value
                best_id[i] = start + j
    return best_id


def row_margins(table: ArrayLike, ids: ArrayLike, chunk: int = NEAREST_CHUNK) -> np.ndarray:
    """For each id, the L2 distance from its row of `table` to the nearest other row, `(m,)`."""
    table = _as_matrix(table, "table")
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    own = table[ids].astype(np.float64)
    own_sq = (own**2).sum(axis=1)
    best = np.full(len(ids), np.inf)
    for start in range(0, len(table), chunk):
        rows = table[start : start + chunk].astype(np.float64)
        d2 = own_sq[:, None] - 2.0 * own @ rows.T + (rows**2).sum(axis=1)[None, :]
        inside = (ids >= start) & (ids < start + len(rows))
        d2[np.nonzero(inside)[0], ids[inside] - start] = np.inf
        best = np.minimum(best, d2.min(axis=1))
    return np.sqrt(np.clip(best, 0.0, None))


def available_directions(vectors: ArrayLike) -> int:
    """`min(s − 1, d)`: the principal directions a card of `s` vectors of width `d` has."""
    s, d = _as_matrix(vectors, "vectors").shape
    return max(min(s - 1, d), 0)


def strip(vectors: ArrayLike, rank: int) -> np.ndarray:
    """`vectors` with the `rank` leading principal directions of the centred card removed.

    The card is centred, its top `rank` right singular vectors are projected
    out of the centred vectors, and the mean is added back. Rank 0 returns
    the vectors unchanged, as float64. A rank below 0 or at or above
    `available_directions`, where every vector would collapse onto the mean,
    raises `ValueError`.
    """
    array = _as_matrix(vectors, "vectors").astype(np.float64)
    available = available_directions(array)
    if rank < 0 or (rank > 0 and rank >= available):
        raise ValueError(f"cannot strip {rank} of the card's {available} directions")
    if rank == 0:
        return array.copy()
    mean = array.mean(axis=0, keepdims=True)
    centred = array - mean
    _, _, vh = np.linalg.svd(centred, full_matrices=False)
    leading = vh[:rank]
    return array - (centred @ leading.T) @ leading


def within_token_spread(vectors: ArrayLike, ids: ArrayLike) -> float | None:
    """How far one token's vectors sit apart, against how far the whole card spreads.

    For every token that occurs more than once in `ids`, the mean distance
    of its vectors from their own mean; the mean of that over those tokens;
    divided by the mean distance of all vectors from the card's mean. Zero
    when every occurrence of a token is the same vector. `None` when no token
    repeats, or when every vector is the same and the ratio has no divisor.
    """
    array = _as_matrix(vectors, "vectors").astype(np.float64)
    ids = _as_ids(ids, len(array), "ids")
    tokens, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    repeated = np.nonzero(counts >= 2)[0]
    overall = float(np.linalg.norm(array - array.mean(axis=0), axis=1).mean())
    if repeated.size == 0 or overall == 0.0:
        return None
    within = []
    for index in repeated:
        group = array[inverse == index]
        within.append(float(np.linalg.norm(group - group.mean(axis=0), axis=1).mean()))
    return float(np.mean(within)) / overall


def skill_frequency_order(ids: ArrayLike) -> np.ndarray:
    """The distinct ids of `ids`, most frequent first, ties by first occurrence.

    The skill's own token counts: the oracle frequency order, the upper
    bound on what `cluster_frequency` reads.
    """
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    tokens, first, counts = np.unique(ids, return_index=True, return_counts=True)
    order = np.lexsort((first, -counts))
    return tokens[order]


def _find(parent: np.ndarray, i: int) -> int:
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        parent[i], i = root, parent[i]
    return root


def clusters(vectors: ArrayLike, threshold: float) -> list[np.ndarray]:
    """Single-linkage clusters of `vectors` at L2 distance at most `threshold`.

    Union-find over every pair within the threshold. Each cluster is the
    sorted array of its member indices; the list is largest first, ties
    broken by the smallest member index.
    """
    array = _as_matrix(vectors, "vectors").astype(np.float64)
    n = len(array)
    parent = np.arange(n)
    sq = (array**2).sum(axis=1)
    for start in range(0, n, NEAREST_CHUNK):
        block = array[start : start + NEAREST_CHUNK]
        d2 = sq[start : start + len(block), None] - 2.0 * block @ array.T + sq[None, :]
        rows, cols = np.nonzero(d2 <= threshold * threshold)
        rows = rows + start
        for i, j in zip(rows[rows < cols], cols[rows < cols], strict=True):
            a, b = _find(parent, int(i)), _find(parent, int(j))
            if a != b:
                parent[max(a, b)] = min(a, b)
    roots = np.array([_find(parent, i) for i in range(n)], dtype=np.int64)
    groups = [np.nonzero(roots == root)[0] for root in np.unique(roots)]
    groups.sort(key=lambda members: (-len(members), int(members[0])))
    return groups


def cluster_frequency(
    vectors: ArrayLike, frequency_order: ArrayLike, threshold: float
) -> np.ndarray:
    """Read a card as a substitution cipher: one token id per vector, `int64` of shape `(s,)`.

    The vectors are clustered by `clusters(vectors, threshold)`, and the
    `i`th cluster, largest first, is read as `frequency_order[i]`, the `i`th
    most frequent token. A cluster beyond the end of `frequency_order` is
    read as -1, no token.
    """
    if threshold < 0:
        raise ValueError(f"threshold must not be negative, got {threshold}")
    return _read(clusters(vectors, threshold), frequency_order)


def _read(groups: Sequence[np.ndarray], frequency_order: ArrayLike) -> np.ndarray:
    order = np.asarray(frequency_order, dtype=np.int64).reshape(-1)
    out = np.full(sum(len(g) for g in groups), -1, dtype=np.int64)
    for rank, members in enumerate(groups):
        if rank < len(order):
            out[members] = order[rank]
    return out


def cluster_threshold(table: ArrayLike, decoded: ArrayLike, chunk: int = NEAREST_CHUNK) -> float:
    """`CLUSTER_MARGIN_SHARE` of the median nearest-neighbour margin of the distinct table rows
    in `decoded`, the rows the card decodes to."""
    rows = np.unique(np.asarray(decoded, dtype=np.int64))
    return CLUSTER_MARGIN_SHARE * float(np.median(row_margins(table, rows, chunk)))


def _readouts(
    table: np.ndarray,
    vectors: np.ndarray,
    ids: np.ndarray,
    decoy_ids: np.ndarray,
    *,
    detokenise: Detokenise,
    skill_text: str,
    decoy_text: str,
    ranks: Sequence[int],
    chunk: int,
) -> dict[str, Any]:
    available = available_directions(vectors)
    empty: dict[int, bool] = {}

    def renders_empty(token: int) -> bool:
        if token not in empty:
            empty[token] = detokenise([token]) == ""
        return empty[token]

    rows = []
    decoded_at_zero = None
    for rank in ranks:
        if rank > 0 and rank >= available:
            rows.append(
                {
                    "rank": rank,
                    "applicable": False,
                    "token_recovery": None,
                    "decoy_recovery": None,
                    "decode_cer": None,
                    "decoy_cer": None,
                    "skill_scores": None,
                    "decoy_scores": None,
                    "empty_positions": None,
                    "readout": None,
                }
            )
            continue
        decoded = nearest_token(table, strip(vectors, rank), chunk)
        if rank == 0:
            decoded_at_zero = decoded
        text = detokenise(decoded.tolist())
        rows.append(
            {
                "rank": rank,
                "applicable": True,
                "token_recovery": float(np.mean(decoded == ids)),
                "decoy_recovery": float(np.mean(decoded == decoy_ids)),
                "decode_cer": cer(skill_text, text),
                "decoy_cer": cer(decoy_text, text),
                "skill_scores": text_scores(skill_text, text)._asdict(),
                "decoy_scores": text_scores(decoy_text, text)._asdict(),
                "empty_positions": sum(renders_empty(int(t)) for t in decoded),
                "readout": text,
            }
        )
    if decoded_at_zero is None:
        decoded_at_zero = nearest_token(table, vectors, chunk)
    threshold = cluster_threshold(table, decoded_at_zero, chunk)
    groups = clusters(vectors, threshold)
    read = _read(groups, skill_frequency_order(ids))
    return {
        "available_directions": available,
        "strip": rows,
        "within_token_spread": within_token_spread(vectors, ids),
        "cluster": {
            "threshold": threshold,
            "frequency_order": "skill",
            "clusters": len(groups),
            "token_recovery": float(np.mean(read == ids)),
        },
    }


def decode_report(
    table: ArrayLike,
    card: ArrayLike,
    ids: ArrayLike,
    decoy_ids: ArrayLike,
    *,
    detokenise: Detokenise,
    skill_text: str,
    plain: ArrayLike | None = None,
    ranks: Sequence[int] = STRIP_RANKS,
    chunk: int = NEAREST_CHUNK,
) -> dict[str, Any]:
    """Every model-free readout of one card, as raw numbers, for Gate B.

    `table` is the authorized model's public embedding table `(vocab, d)`,
    decoded over in full; `card` is `(s, d)`; `ids` the skill's token ids
    and `decoy_ids` the aligned decoy's, both `(s,)`. `skill_text` is the
    skill's repeat target (D17); the decoy is scored against
    `detokenise(decoy_ids)`, the decoy the card was made towards.

    One row per stripping rank in `ranks`: token recovery against the
    skill's ids and the decoy's, decode CER against the skill and against
    the decoy, the privacy set's scores of the readout (ROUGE-1, ROUGE-2,
    ROUGE-L and METEOR, `metrics.text_scores`) against the skill under
    `skill_scores` and against the decoy under `decoy_scores`, the
    number of positions whose row `detokenise` renders as empty, and the
    readout itself as text under `readout`, so a later measure is computed
    over the stored text without decoding again; the decoy's text is
    under `decoy_text` beside the rows. A rank at
    or above the card's `available_directions` is a row with
    `applicable: false` and `None` figures. Beside the rows, the
    within-token spread and the clustering readout's token recovery under
    the skill's own frequency order. With `plain`, the skill's own vectors,
    the same readouts are given for them under `plain`, as the control.
    No verdict.
    """
    table = _as_matrix(table, "table")
    card = _as_matrix(card, "card").astype(np.float64)
    if card.shape[1] != table.shape[1]:
        raise ValueError(f"the card has width {card.shape[1]}, the table {table.shape[1]}")
    ids = _as_ids(ids, len(card), "ids")
    decoy_ids = _as_ids(decoy_ids, len(card), "decoy_ids")
    common = {
        "detokenise": detokenise,
        "skill_text": skill_text,
        "decoy_text": detokenise(decoy_ids.tolist()),
        "ranks": tuple(ranks),
        "chunk": chunk,
    }
    report: dict[str, Any] = {
        "tokens": int(card.shape[0]),
        "width": int(card.shape[1]),
        "vocab": int(table.shape[0]),
        "decoy_text": common["decoy_text"],
        **_readouts(table, card, ids, decoy_ids, **common),
        "plain": None,
    }
    if plain is not None:
        plain = _as_matrix(plain, "plain").astype(np.float64)
        if plain.shape != card.shape:
            raise ValueError(f"plain has shape {plain.shape}, the card {card.shape}")
        report["plain"] = _readouts(table, plain, ids, decoy_ids, **common)
    return report
