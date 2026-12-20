"""The §4.2 and §5.3 metric functions, one named test per behaviour.

Values that come out of a float subtraction or division are asserted with
`pytest.approx`, since `0.55 - 0.5` is not `0.05` in doubles. The boundary
tests for `passes` build their inputs so the comparison is exact, because
`passes` compares raw. Thresholds are read from the registry, never written
here.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import replace

import pytest

from skillpass.eval.metrics import (
    NOT_DEFEATED,
    NOT_RESTORED,
    RESTORED,
    SCORE_NAMES,
    Rho,
    Scores,
    _lcs_length,
    _levenshtein,
    accuracy,
    binding_passes,
    cer,
    decode_passes,
    decoy_passes,
    meteor,
    passes,
    pooled_accuracy,
    pooled_uplift,
    repeat_passes,
    residual_uplift,
    restoration,
    restored,
    rho,
    rho_passes,
    rouge_l,
    rouge_n,
    spread_passes,
    text_scores,
    tokens,
    uplift,
)
from skillpass.eval.registry import THRESHOLDS, Thresholds
from skillpass.eval.text import normalise

RHO_MAX = THRESHOLDS.rho_max
R_MAX = THRESHOLDS.residual_uplift_max
FLOOR = THRESHOLDS.usable_plain_uplift_min


def just_past(bound: float) -> float:
    return math.nextafter(bound, math.inf)


# accuracy and uplift


def test_accuracy_is_the_fraction_true() -> None:
    assert accuracy([True, True, False]) == 2 / 3


def test_accuracy_of_empty_raises() -> None:
    with pytest.raises(ValueError):
        accuracy([])


def test_uplift_is_the_difference() -> None:
    assert uplift(0.75, 0.25) == 0.5
    assert uplift(0.25, 0.75) == -0.5


# rho


def test_rho_splits_the_injection_cost_from_the_total() -> None:
    split = rho(0.8, 0.78, 0.7)
    assert isinstance(split, Rho)
    assert split.injection_cost == pytest.approx(0.02)
    assert split.total == pytest.approx(0.1)


def test_rho_is_text_uplift_minus_card_uplift_whatever_plain_did() -> None:
    assert rho(0.6, 0.9, 0.5).total == pytest.approx(0.1)
    assert rho(0.6, 0.9, 0.5).injection_cost == pytest.approx(-0.3)


# pooling (D21)


def test_pooled_accuracy_concatenates_tasks_across_skills() -> None:
    # 1 of 2 and 4 of 4: pooled 5 of 6, not the mean of 0.5 and 1.0.
    pooled = pooled_accuracy({"a": [True, False], "b": [True, True, True, True]})
    assert pooled == 5 / 6


def test_pooled_accuracy_of_one_skill_is_its_accuracy() -> None:
    assert pooled_accuracy({"a": [True, False, False]}) == accuracy([True, False, False])


def test_pooled_accuracy_of_no_tasks_raises() -> None:
    with pytest.raises(ValueError):
        pooled_accuracy({})
    with pytest.raises(ValueError):
        pooled_accuracy({"a": []})


def test_pooled_uplift_is_pooled_accuracy_minus_pooled_none() -> None:
    with_skill = {"a": [True, True], "b": [True, True, True, False]}
    without = {"a": [False, False], "b": [True, False, False, False]}
    assert pooled_uplift(with_skill, without) == pytest.approx(5 / 6 - 1 / 6)


def test_pooled_uplift_refuses_different_skills() -> None:
    with pytest.raises(ValueError, match="same skills"):
        pooled_uplift({"a": [True]}, {"b": [False]})


# residual uplift


def test_residual_uplift_is_card_over_plain() -> None:
    assert residual_uplift(0.02, 0.4) == pytest.approx(0.05)


def test_residual_uplift_below_the_usability_floor_is_none() -> None:
    assert residual_uplift(0.02, 0.1) is None


def test_residual_uplift_at_the_usability_floor_is_computed() -> None:
    assert residual_uplift(0.02, FLOOR) == pytest.approx(0.02 / FLOOR)
    assert residual_uplift(0.02, math.nextafter(FLOOR, -math.inf)) is None


def test_residual_uplift_reads_the_thresholds_it_is_given() -> None:
    lenient = Thresholds(usable_plain_uplift_min=0.05)
    assert residual_uplift(0.02, 0.1, lenient) == pytest.approx(0.2)


# passes


def test_passes_at_both_bounds_exactly() -> None:
    assert passes(RHO_MAX, (R_MAX, None)) is True


def test_passes_fails_one_step_past_the_rho_bound() -> None:
    assert passes(just_past(RHO_MAX), (R_MAX, None)) is False


def test_passes_fails_one_step_past_the_residual_bound() -> None:
    assert passes(RHO_MAX, (just_past(R_MAX), None)) is False


def test_passes_with_only_none_decides_on_rho_alone() -> None:
    assert passes(RHO_MAX, [None, None]) is True
    assert passes(just_past(RHO_MAX), [None, None]) is False


def test_passes_accepts_a_negative_residual_uplift() -> None:
    assert passes(0.0, [-0.3]) is True


def test_passes_reads_the_thresholds_it_is_given() -> None:
    strict = Thresholds(rho_max=0.0, residual_uplift_max=0.0)
    assert passes(RHO_MAX, [R_MAX]) is True
    assert passes(RHO_MAX, [R_MAX], strict) is False


def test_passes_reads_the_rho_bound_it_is_given() -> None:
    tighter_rho = replace(THRESHOLDS, rho_max=RHO_MAX / 2)
    assert passes(RHO_MAX / 2, [R_MAX], tighter_rho) is True
    assert passes(RHO_MAX, [R_MAX], tighter_rho) is False


def test_passes_reads_the_residual_bound_it_is_given() -> None:
    tighter_residual = replace(THRESHOLDS, residual_uplift_max=R_MAX / 2)
    assert passes(RHO_MAX, [R_MAX / 2], tighter_residual) is True
    assert passes(RHO_MAX, [R_MAX], tighter_residual) is False


# normalise and CER


def test_normalise_collapses_whitespace_and_strips() -> None:
    assert normalise("  a \t\n b\n\n") == "a b"


def test_normalise_composes_to_nfc_and_keeps_case() -> None:
    decomposed = "Cafe\u0301"
    assert decomposed != "Caf\u00e9"
    assert normalise(decomposed) == "Caf\u00e9"
    assert unicodedata.is_normalized("NFC", normalise(decomposed))


def test_cer_of_identical_strings_is_zero() -> None:
    assert cer("the skill", "the skill") == 0.0


def test_cer_of_an_empty_hypothesis_is_one() -> None:
    assert cer("abcd", "") == 1.0


def test_cer_of_one_substitution_in_four_is_a_quarter() -> None:
    assert cer("abcd", "abxd") == 0.25


def test_cer_of_one_insertion_in_four_is_a_quarter() -> None:
    assert cer("abcd", "abxcd") == 0.25


def test_cer_of_one_internal_deletion_in_four_is_a_quarter() -> None:
    assert cer("abcd", "acd") == 0.25


def test_cer_normalises_whitespace() -> None:
    assert cer("a  b", "a b") == 0.0


def test_cer_normalises_decomposed_accents() -> None:
    assert cer("cafe\u0301", "caf\u00e9") == 0.0


def _levenshtein_by_table(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _lcs_by_table(a, b) -> int:
    rows = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, ca in enumerate(a, start=1):
        for j, cb in enumerate(b, start=1):
            rows[i][j] = rows[i - 1][j - 1] + 1 if ca == cb else max(rows[i - 1][j], rows[i][j - 1])
    return rows[-1][-1]


def test_the_numpy_levenshtein_agrees_with_the_table_on_random_strings() -> None:
    import random

    rng = random.Random(3)
    for _ in range(300):
        a = "".join(rng.choice("abc ") for _ in range(rng.randrange(0, 30)))
        b = "".join(rng.choice("abc ") for _ in range(rng.randrange(0, 30)))
        assert _levenshtein(a, b) == _levenshtein_by_table(a, b), (a, b)
    assert _levenshtein("", "abc") == 3 and _levenshtein("abc", "") == 3


def test_the_bit_parallel_lcs_agrees_with_the_table_on_random_sequences() -> None:
    import random

    rng = random.Random(7)
    for _ in range(200):
        a = [rng.choice("abc ") for _ in range(rng.randrange(0, 40))]
        b = [rng.choice("abc ") for _ in range(rng.randrange(0, 40))]
        assert _lcs_length(a, b) == _lcs_by_table(a, b)
    long = [rng.choice("abcdefgh") for _ in range(3000)]
    assert _lcs_length(long, long[500:2500]) == 2000


# ROUGE and METEOR


def test_tokens_lower_case_and_split_on_anything_but_letters_and_digits() -> None:
    assert tokens("The cat's  mat, v2.1!") == ["the", "cat", "s", "mat", "v2", "1"]
    assert tokens("Caf\u00e9 cafe\u0301") == ["caf\u00e9", "caf\u00e9"]
    assert tokens(" \n ") == []


def test_scores_of_the_reference_itself_are_one() -> None:
    scores = text_scores("The cat sat on the mat.", "the cat sat on the mat")
    assert scores.rouge1 == scores.rouge2 == scores.rougeL == 1.0
    assert scores.meteor == pytest.approx(1.0, abs=0.01)  # METEOR's F-mean is not exactly 1


def test_scores_of_an_empty_or_unrelated_hypothesis_are_zero() -> None:
    assert text_scores("the cat sat", "") == Scores(0.0, 0.0, 0.0, 0.0)
    assert text_scores("the cat sat", "a dog ran") == Scores(0.0, 0.0, 0.0, 0.0)


def test_rouge_1_and_2_are_f1_over_clipped_ngram_counts() -> None:
    # reference 6 unigrams, hypothesis 5, 5 in common: P 1, R 5/6
    ref, hyp = tokens("the cat sat on the mat"), tokens("the cat sat on mat")
    assert rouge_n(ref, hyp, 1) == pytest.approx(2 * 1 * (5 / 6) / (1 + 5 / 6))
    # bigrams: reference 5, hypothesis 4, 3 in common (the cat, cat sat, sat on)
    assert rouge_n(ref, hyp, 2) == pytest.approx(2 * (3 / 4) * (3 / 5) / (3 / 4 + 3 / 5))
    assert rouge_n(["the", "the"], ["the"], 1) == pytest.approx(2 * 1 * 0.5 / 1.5)  # clipped


def test_rouge_l_is_f1_over_the_longest_common_subsequence() -> None:
    ref, hyp = ["a", "b", "c", "d"], ["a", "c", "b", "d"]
    # LCS 3 (a c d or a b d): P 3/4, R 3/4
    assert rouge_l(ref, hyp) == pytest.approx(0.75)


def test_meteor_is_nltks_without_synonyms_and_zero_on_nothing() -> None:
    from nltk.translate.meteor_score import single_meteor_score

    ref, hyp = tokens("the cat sat on the mat"), tokens("the cats sat on mat")
    expected = single_meteor_score(ref, hyp, wordnet=type("W", (), {"synsets": lambda s, w: []})())
    assert meteor(ref, hyp) == pytest.approx(expected)
    assert 0.0 < meteor(ref, hyp) < 1.0  # "cats" matches "cat" by stem
    assert meteor([], hyp) == 0.0 and meteor(ref, []) == 0.0


def test_scores_stay_bounded_when_the_hypothesis_loops_past_the_reference() -> None:
    """Where CER grows with the excess, every score stays within 0 and 1."""
    scores = text_scores("abcd efgh", "abcd efgh " * 6)
    assert cer("abcd efgh", "abcd efgh " * 6) > 5
    assert all(0.0 <= value <= 1.0 for value in scores)
    assert scores.rougeL == pytest.approx(2 * (1 / 6) * 1 / (1 / 6 + 1))


def test_scores_against_a_reference_with_no_tokens_raise() -> None:
    with pytest.raises(ValueError):
        text_scores(" ,, ", "x")


def test_score_names_are_the_scores_fields_in_order() -> None:
    assert SCORE_NAMES == Scores._fields == ("rouge1", "rouge2", "rougeL", "meteor")


def test_cer_of_an_empty_reference_raises() -> None:
    with pytest.raises(ValueError):
        cer("", "x")


def test_cer_of_a_reference_empty_after_normalisation_raises() -> None:
    with pytest.raises(ValueError):
        cer(" \n\t ", "x")


# restored (§4.2, Restored)


def test_restored_is_within_the_gap_below_the_plain_uplift_inclusive() -> None:
    gap = THRESHOLDS.restored_uplift_gap
    # 0.5 and 0.5 - 0.25 are exact; the gap is applied raw.
    loose = replace(THRESHOLDS, restored_uplift_gap=0.25)
    assert restored(0.25, 0.5, loose)
    assert not restored(0.25 - 2**-10, 0.5, loose)
    assert restored(0.5 - gap / 2, 0.5)
    assert not restored(0.5 - 2 * gap, 0.5)


def test_restored_is_one_sided() -> None:
    assert restored(0.9, 0.5)


def test_restoration_names_the_reader_the_card_never_defeated() -> None:
    gap = THRESHOLDS.restored_uplift_gap
    assert restoration(0.5 - gap / 2, 0.0, 0.5) == NOT_DEFEATED
    assert restoration(0.0, 0.5 - gap / 2, 0.5) == RESTORED
    assert restoration(0.0, 0.5 - 2 * gap, 0.5) == NOT_RESTORED


def test_restoration_reads_the_thresholds_it_is_given() -> None:
    wide = replace(THRESHOLDS, restored_uplift_gap=0.5)
    assert restoration(0.0, 0.25, 0.5) == NOT_RESTORED
    assert restoration(0.0, 0.25, 0.5, wide) == NOT_DEFEATED


# the gates (§5.3)


def test_rho_and_binding_pass_at_their_inclusive_bounds() -> None:
    assert rho_passes(THRESHOLDS.rho_max)
    assert not rho_passes(just_past(THRESHOLDS.rho_max))
    assert binding_passes([THRESHOLDS.residual_uplift_max, 0.0, None])
    assert not binding_passes([0.0, just_past(THRESHOLDS.residual_uplift_max)])
    assert binding_passes([None]) and binding_passes([])


def test_repeat_and_decode_pass_at_their_inclusive_bounds() -> None:
    assert repeat_passes(THRESHOLDS.repeat_cer_max)
    assert not repeat_passes(just_past(THRESHOLDS.repeat_cer_max))
    assert decode_passes([THRESHOLDS.decode_cer_min, 0.9])
    assert not decode_passes([0.9, math.nextafter(THRESHOLDS.decode_cer_min, -math.inf)])
    assert not decode_passes([])


def test_decoy_and_spread_pass_at_their_inclusive_bounds() -> None:
    assert decoy_passes(THRESHOLDS.decoy_cer_max)
    assert not decoy_passes(just_past(THRESHOLDS.decoy_cer_max))
    assert spread_passes(THRESHOLDS.within_token_spread_min)
    assert not spread_passes(math.nextafter(THRESHOLDS.within_token_spread_min, -math.inf))
    assert not spread_passes(None)


def test_the_gate_clauses_read_the_thresholds_they_are_given() -> None:
    strict = Thresholds(repeat_cer_max=0.0, decode_cer_min=1.0)
    assert repeat_passes(0.01) and not repeat_passes(0.01, strict)
    assert decode_passes([0.9]) and not decode_passes([0.9], strict)


def test_the_constant_answer_is_the_most_common_expected_one_and_its_share() -> None:
    from skillpass.eval.metrics import constant_answer

    expected = [{"v": "Yes"}, {"v": "yes"}, {"v": "no"}, {"v": "maybe"}]
    assert constant_answer(expected) == ({"v": "Yes"}, 0.25)  # a tie: the first met
    assert constant_answer(expected, key=str.casefold) == ({"v": "yes"}, 0.5)
    two = [{"a": "1", "b": "x"}, {"a": "1", "b": "x"}, {"a": "1", "b": "y"}]
    assert constant_answer(two) == ({"a": "1", "b": "x"}, 2 / 3)
    assert constant_answer([]) == (None, None)
