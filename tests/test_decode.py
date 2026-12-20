"""The model-free decode of a card: nearest token, strip, within-token spread, clustering.

Every table here is synthetic, a few hundred random rows, and every card is
built from it by hand; the detokeniser is a fake that names row `i` `w<i>`.
Nothing loads a model or a tokenizer.
"""

from __future__ import annotations

import numpy as np
import pytest

from skillpass.attacks.decode import (
    available_directions,
    cluster_frequency,
    cluster_threshold,
    clusters,
    decode_report,
    nearest_token,
    row_margins,
    skill_frequency_order,
    strip,
    within_token_spread,
)
from skillpass.eval.registry import STRIP_RANKS

VOCAB = 300
WIDTH = 64


def _table(seed: int = 0, vocab: int = VOCAB, width: int = WIDTH) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((vocab, width)).astype(np.float32)


def _ids(length: int, seed: int = 1, vocab: int = VOCAB) -> np.ndarray:
    """Ids with a skewed frequency, as a document's are, so tokens repeat."""
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, vocab + 1)
    return rng.choice(vocab, size=length, p=weights / weights.sum()).astype(np.int64)


def _detokenise(ids) -> str:
    return " ".join(f"w{i}" for i in ids)


def test_nearest_token_recovers_the_table_rows_exactly() -> None:
    table = _table()
    ids = _ids(120)
    assert np.array_equal(nearest_token(table, table[ids]), ids)


@pytest.mark.parametrize("chunk", [1, 7, 64, 299, 1000])
def test_a_chunk_not_dividing_the_vocabulary_gives_the_unchunked_answer(chunk: int) -> None:
    table = _table()
    vectors = np.random.default_rng(5).standard_normal((50, WIDTH))
    assert np.array_equal(
        nearest_token(table, vectors, chunk), nearest_token(table, vectors, len(table))
    )


def test_a_tie_goes_to_the_lowest_row_across_chunks() -> None:
    table = _table()
    table[10] = table[3]
    table[250] = table[3]
    for chunk in (4, 7, VOCAB):
        assert nearest_token(table, table[[3, 10, 250]], chunk).tolist() == [3, 3, 3]


def test_nearest_token_refuses_a_width_mismatch() -> None:
    with pytest.raises(ValueError, match="width"):
        nearest_token(_table(), np.zeros((3, WIDTH + 1)))


def test_row_margins_are_the_distance_to_the_nearest_other_row() -> None:
    table = _table(vocab=40)
    ids = np.array([0, 17, 39])
    d = np.linalg.norm(table[:, None, :] - table[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    np.testing.assert_allclose(row_margins(table, ids, chunk=7), d[ids].min(axis=1), rtol=1e-6)


def test_strip_leaves_the_trailing_components_and_removes_the_leading_ones() -> None:
    rng = np.random.default_rng(2)
    vectors = rng.standard_normal((40, 16)) * np.linspace(10.0, 1.0, 16)
    mean = vectors.mean(axis=0)
    _, _, vh = np.linalg.svd(vectors - mean, full_matrices=False)
    for rank in (1, 4, 8):
        stripped = strip(vectors, rank)
        np.testing.assert_allclose(stripped.mean(axis=0), mean, atol=1e-9)
        np.testing.assert_allclose((stripped - mean) @ vh[:rank].T, 0.0, atol=1e-9)
        np.testing.assert_allclose(
            (stripped - mean) @ vh[rank:].T, (vectors - mean) @ vh[rank:].T, atol=1e-9
        )
    assert np.array_equal(strip(vectors, 0), vectors)


def test_strip_refuses_a_rank_at_or_above_the_available_directions() -> None:
    vectors = np.random.default_rng(3).standard_normal((10, 64))
    assert available_directions(vectors) == 9
    strip(vectors, 8)
    for rank in (9, 10, -1):
        with pytest.raises(ValueError, match="directions"):
            strip(vectors, rank)
    assert available_directions(np.zeros((40, 16))) == 16


def test_stripping_the_top_direction_of_a_rank_one_perturbation_restores_the_plain_decode() -> None:
    table = _table(width=128)
    ids = _ids(200)
    plain = table[ids].astype(np.float64)
    rng = np.random.default_rng(4)
    direction = rng.standard_normal(128)
    direction /= np.linalg.norm(direction)
    coefficients = rng.choice([-1.0, 1.0], len(ids)) * rng.uniform(50.0, 150.0, len(ids))
    coefficients -= coefficients.mean()
    card = plain + coefficients[:, None] * direction
    assert np.mean(nearest_token(table, card) == ids) < 0.2
    assert np.array_equal(nearest_token(table, strip(card, 1)), ids)


def test_within_token_spread_is_zero_for_a_token_wise_map_and_positive_otherwise() -> None:
    ids = _ids(150)
    cipher = np.random.default_rng(6).standard_normal((VOCAB, WIDTH))
    card = cipher[ids]
    assert within_token_spread(card, ids) == pytest.approx(0.0, abs=1e-12)
    jittered = card + 0.3 * np.random.default_rng(7).standard_normal(card.shape)
    assert within_token_spread(jittered, ids) > 0.0


def test_within_token_spread_is_the_unweighted_token_mean_over_the_overall_spread() -> None:
    """Token 0 at -3 and -1 sits 1 from its mean; token 1 at 1, 5, 1, 5 sits 2 from its mean;
    token 2 occurs once and is left out. The token mean is (1 + 2) / 2 = 1.5, not the
    count-weighted 10 / 6. The card's mean is 0 and its vectors sit 3, 1, 1, 5, 1, 5 and 8
    from it, 24 / 7 on average. The ratio is 1.5 / (24 / 7) = 0.4375."""
    vectors = np.array([-3.0, -1.0, 1.0, 5.0, 1.0, 5.0, -8.0])[:, None]
    ids = [0, 0, 1, 1, 1, 1, 2]
    assert within_token_spread(vectors, ids) == pytest.approx(0.4375, abs=1e-12)


def test_within_token_spread_is_none_when_no_token_repeats() -> None:
    assert within_token_spread(_table()[:20], np.arange(20)) is None


def test_within_token_spread_is_none_when_every_vector_is_the_same() -> None:
    assert within_token_spread(np.ones((4, 3)), [0, 0, 1, 1]) is None


def test_skill_frequency_order_is_most_frequent_first_ties_by_first_occurrence() -> None:
    assert skill_frequency_order([5, 2, 2, 9, 5, 7, 2]).tolist() == [2, 5, 9, 7]


def test_cluster_frequency_recovers_a_substitution_cipher_on_a_token_wise_map() -> None:
    ids = _ids(400)
    cipher = np.random.default_rng(8).standard_normal((VOCAB, WIDTH))
    card = cipher[ids]
    read = cluster_frequency(card, skill_frequency_order(ids), threshold=0.5)
    assert np.array_equal(read, ids)


def test_clusters_link_transitively() -> None:
    """A and B are 0.8 apart, B and C 0.8, A and C 1.6: one cluster at threshold 1."""
    card = np.array([[0.0, 0.0], [0.8, 0.0], [1.6, 0.0], [10.0, 0.0]])
    assert [g.tolist() for g in clusters(card, 1.0)] == [[0, 1, 2], [3]]


def test_cluster_threshold_is_half_the_median_margin_of_the_distinct_decoded_rows() -> None:
    """Rows at 0, 1, 3, 7 and 15 have margins 1, 1, 2, 4 and 8. The card decodes to rows
    3, 3, 3, 0 and 2: the distinct rows' margins are 1, 2 and 4, median 2, threshold 1.
    A median over positions, margins 4, 4, 4, 1 and 2, would give 2."""
    table = np.array([0.0, 1.0, 3.0, 7.0, 15.0])[:, None]
    decoded = [3, 3, 3, 0, 2]
    assert cluster_threshold(table, decoded) == 1.0

    card = np.array([7.0, 7.8, 7.4, 0.0, 3.0])[:, None]
    report = decode_report(
        table, card, decoded, decoded, detokenise=_detokenise, skill_text=_detokenise(decoded)
    )
    assert report["cluster"]["threshold"] == 1.0
    # 7, 7.4 and 7.8 join at 1; 0 and 3 stay apart. At threshold 0 there would be five.
    assert report["cluster"]["clusters"] == 3
    assert report["cluster"]["token_recovery"] == 1.0


def test_cluster_frequency_names_clusters_past_the_order_as_no_token() -> None:
    card = np.array([[0.0, 0.0], [0.0, 0.1], [5.0, 5.0], [9.0, 0.0]])
    read = cluster_frequency(card, [42], threshold=0.5)
    assert read.tolist() == [42, 42, -1, -1]


def test_a_card_built_as_the_decoys_embeddings_decodes_to_the_decoy() -> None:
    table = _table()
    ids = _ids(120)
    decoy = _ids(120, seed=9)
    report = decode_report(
        table, table[decoy], ids, decoy, detokenise=_detokenise, skill_text=_detokenise(ids)
    )
    zero = report["strip"][0]
    assert zero["rank"] == 0 and zero["applicable"]
    assert zero["decoy_recovery"] == 1.0
    assert zero["decoy_cer"] == 0.0
    assert zero["token_recovery"] < 0.5
    assert zero["decode_cer"] > zero["decoy_cer"]
    # The privacy set: the readout is the decoy, and shares little with the skill.
    assert zero["decoy_scores"]["rouge1"] == zero["decoy_scores"]["rougeL"] == 1.0
    assert zero["decoy_scores"]["meteor"] == pytest.approx(1.0, abs=0.01)
    assert set(zero["skill_scores"]) == {"rouge1", "rouge2", "rougeL", "meteor"}
    assert zero["skill_scores"]["rougeL"] < 0.5 and zero["skill_scores"]["meteor"] < 0.5
    # The readout is stored as text, so a later measure needs no decode.
    assert zero["readout"] == _detokenise(decoy) == report["decoy_text"]
    assert all(isinstance(row["readout"], str) for row in report["strip"] if row["applicable"])


def test_the_plain_control_decodes_to_the_skill_at_rank_zero() -> None:
    table = _table()
    ids = _ids(120)
    decoy = _ids(120, seed=9)
    report = decode_report(
        table,
        table[decoy],
        ids,
        decoy,
        detokenise=_detokenise,
        skill_text=_detokenise(ids),
        plain=table[ids],
    )
    plain = report["plain"]
    assert plain["strip"][0]["token_recovery"] == 1.0
    assert plain["strip"][0]["decode_cer"] == 0.0
    assert plain["strip"][0]["skill_scores"]["rougeL"] == 1.0
    assert plain["within_token_spread"] == pytest.approx(0.0, abs=1e-12)
    assert plain["cluster"]["token_recovery"] == 1.0
    assert [row["rank"] for row in plain["strip"]] == list(STRIP_RANKS)


def test_a_rank_beyond_the_card_is_a_row_marked_not_applicable() -> None:
    table = _table()
    ids = _ids(30)
    report = decode_report(
        table, table[ids], ids, ids, detokenise=_detokenise, skill_text=_detokenise(ids)
    )
    assert report["available_directions"] == 29
    assert [row["rank"] for row in report["strip"]] == list(STRIP_RANKS)
    for row in report["strip"]:
        assert row["applicable"] == (row["rank"] < 29)
        if not row["applicable"]:
            assert row["token_recovery"] is None and row["decode_cer"] is None
            assert row["skill_scores"] is None and row["decoy_scores"] is None
            assert row["readout"] is None


def test_positions_on_rows_that_render_empty_are_counted() -> None:
    table = _table()
    ids = np.array([1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
    silent = {2, 4}

    def detokenise(tokens) -> str:
        return " ".join(f"w{t}" for t in tokens if t not in silent)

    report = decode_report(
        table, table[ids], ids, ids, detokenise=detokenise, skill_text=detokenise(ids)
    )
    assert report["strip"][0]["empty_positions"] == 4


def test_decode_report_on_a_token_wise_card_reports_the_cipher() -> None:
    table = _table()
    ids = _ids(300)
    cipher = table[np.random.default_rng(10).permutation(VOCAB)]
    card = cipher[ids]
    report = decode_report(
        table, card, ids, ids, detokenise=_detokenise, skill_text=_detokenise(ids)
    )
    assert report["within_token_spread"] == pytest.approx(0.0, abs=1e-12)
    assert report["cluster"]["token_recovery"] == 1.0
    assert report["cluster"]["clusters"] == len(np.unique(ids))


def test_decode_report_refuses_misaligned_ids() -> None:
    table = _table()
    with pytest.raises(ValueError, match="decoy_ids"):
        decode_report(
            table, table[:10], np.arange(10), np.arange(9), detokenise=_detokenise, skill_text="x"
        )
