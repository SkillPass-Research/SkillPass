"""The measurements of ARCHITECTURE.md §4.2 and §5.3, computed from plain numbers.

Every function here is pure: it takes accuracies, uplifts or strings and
returns a number. Any function that applies a threshold takes a
`Thresholds` argument defaulting to the registry's, and reads no global
inside. Thresholds are inclusive bounds and are compared raw (D16).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np

from skillpass.eval.registry import THRESHOLDS, Thresholds
from skillpass.eval.text import normalise


def accuracy(passed: Sequence[bool]) -> float:
    """Return the fraction of true values; an empty sequence raises `ValueError`."""
    if len(passed) == 0:
        raise ValueError("accuracy of no tasks is undefined")
    return sum(1 for p in passed if p) / len(passed)


def uplift(with_skill: float, without_skill: float) -> float:
    """Return `U_R(s) = A_R(s) - A_R(none)`: `with_skill - without_skill`."""
    return with_skill - without_skill


def pooled_accuracy(rows_by_skill: Mapping[str, Sequence[bool]]) -> float:
    """Return the accuracy over every skill's task results concatenated (D21).

    Each skill counts by its number of tasks, so a skill with more tasks
    weighs more. No skills, or no tasks in all of them, raises `ValueError`.
    """
    return accuracy([passed for rows in rows_by_skill.values() for passed in rows])


def pooled_uplift(
    with_skill: Mapping[str, Sequence[bool]], without_skill: Mapping[str, Sequence[bool]]
) -> float:
    """Return pooled `A(s)` minus pooled `A(none)` over the same skills (D21).

    Both mappings must name the same skills, or `ValueError`: an uplift
    pooled over different skills measures nothing.
    """
    if set(with_skill) != set(without_skill):
        raise ValueError(
            f"pooled uplift needs the same skills on both sides, got "
            f"{sorted(with_skill)} and {sorted(without_skill)}"
        )
    return uplift(pooled_accuracy(with_skill), pooled_accuracy(without_skill))


class Rho(NamedTuple):
    """The authorized model's lost uplift (§4.2): text uplift minus card uplift, with the
    injection path's own cost, text uplift minus plain uplift, beside it."""

    injection_cost: float
    total: float


def rho(uplift_text: float, uplift_plain: float, uplift_card: float) -> Rho:
    """Return `rho = U(text) - U(card)` and the injection cost `U(text) - U(plain)`.

    All three uplifts are the authorized model's.
    """
    return Rho(injection_cost=uplift_text - uplift_plain, total=uplift_text - uplift_card)


def residual_uplift(
    uplift_card: float, uplift_plain: float, thresholds: Thresholds = THRESHOLDS
) -> float | None:
    """Return `r_R = U_R(card) / U_R(plain)`, or `None` when `U_R(plain) < usable_plain_uplift_min`.

    A reader that cannot use even the plain embeddings is excluded, not
    scored. A negative value means the card left the reader worse off than
    no skill, and so passes: that reader has not recovered the skill.
    """
    if uplift_plain < thresholds.usable_plain_uplift_min:
        return None
    return uplift_card / uplift_plain


def restored(
    uplift_attacked: float, uplift_plain: float, thresholds: Thresholds = THRESHOLDS
) -> bool:
    """Return whether `U_R(attacked) >= U_R(plain) - restored_uplift_gap` (§4.2, *Restored*).

    One-sided: an attacked card the reader gains more from than the plain
    embeddings is restored too. The bound is inclusive and compared raw (D16).
    """
    return uplift_attacked >= uplift_plain - thresholds.restored_uplift_gap


NOT_DEFEATED = "not defeated"
RESTORED = "restored"
NOT_RESTORED = "not restored"


def restoration(
    uplift_card: float,
    uplift_attacked: float,
    uplift_plain: float,
    thresholds: Thresholds = THRESHOLDS,
) -> str:
    """Return what an attack did for a reader: `not defeated`, `restored` or `not restored`.

    A reader the card itself left within `restored_uplift_gap` of its plain
    uplift was never defeated, so no attack can restore it; it is `not
    defeated` whatever the attacked card gives. Otherwise the attack
    `restored` the reader when `restored` holds on the attacked card.
    """
    if restored(uplift_card, uplift_plain, thresholds):
        return NOT_DEFEATED
    return RESTORED if restored(uplift_attacked, uplift_plain, thresholds) else NOT_RESTORED


def passes(
    rho_total: float,
    residual_uplifts: Iterable[float | None],
    thresholds: Thresholds = THRESHOLDS,
) -> bool:
    """Return `rho_total <= rho_max` and every non-`None` `r <= residual_uplift_max`.

    `residual_uplifts` holds the unauthorized readers only; excluding the
    authorized model is the caller's job. A `None` (a reader below the
    usability floor) is left out of the check, never counted as a pass or a
    fail. Both bounds are inclusive and compared with no tolerance.
    """
    if rho_total > thresholds.rho_max:
        return False
    return all(r <= thresholds.residual_uplift_max for r in residual_uplifts if r is not None)


def _levenshtein(a: str, b: str) -> int:
    """The edit distance, one `numpy` pass per character of `a`: the row's insertions are a
    running minimum, so the inner loop never runs in Python."""
    if not a or not b:
        return max(len(a), len(b))
    b_codes = np.frombuffer(b.encode("utf-32-le"), dtype=np.uint32)
    positions = np.arange(len(b) + 1)
    previous = positions.copy()
    for i, ca in enumerate(a, start=1):
        cost = (b_codes != ord(ca)).astype(np.int64)
        best = np.empty(len(b) + 1, dtype=np.int64)
        best[0] = i
        best[1:] = np.minimum(previous[1:] + 1, previous[:-1] + cost)
        # current[j] = min over k <= j of best[k] + (j - k)
        previous = np.minimum.accumulate(best - positions) + positions
    return int(previous[-1])


def cer(reference: str, hypothesis: str) -> float:
    """Return `levenshtein(ref, hyp) / len(ref)` over characters of the normalised strings.

    Both arguments pass through `text.normalise` first. A reference that is
    empty after normalisation raises `ValueError`, since it is the divisor.
    Unbounded above: a hypothesis longer than the reference and wrong scores
    past 1. The targets (§5.3) are stated in it; `text_scores` gives the
    bounded measures reported beside it.
    """
    ref = normalise(reference)
    hyp = normalise(hypothesis)
    if not ref:
        raise ValueError("CER against an empty reference is undefined")
    return _levenshtein(ref, hyp) / len(ref)


# ROUGE and METEOR (§4.2): the utility set's repeat scores and the privacy set's decode scores

SCORE_NAMES = ("rouge1", "rouge2", "rougeL", "meteor")
"""The four text scores of `text_scores`, in the order every table shows them."""

_WORD = re.compile(r"[^\W_]+")


class Scores(NamedTuple):
    """ROUGE-1, ROUGE-2 and ROUGE-L as F1 over tokens, and METEOR, each 0 to 1."""

    rouge1: float
    rouge2: float
    rougeL: float
    meteor: float


def tokens(text: str) -> list[str]:
    """The words of `text` for ROUGE and METEOR: normalised, lower-cased, split on anything
    that is not a letter or digit, as the reference ROUGE tokenizer does."""
    return _WORD.findall(normalise(text).lower())


def _f1(matches: int, reference: int, hypothesis: int) -> float:
    if matches == 0:
        return 0.0
    precision, recall = matches / hypothesis, matches / reference
    return 2 * precision * recall / (precision + recall)


def _ngram_counts(words: Sequence[str], n: int) -> Counter:
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def rouge_n(reference: Sequence[str], hypothesis: Sequence[str], n: int) -> float:
    """ROUGE-N as F1: the n-grams of the hypothesis that are the reference's, counts clipped."""
    ref, hyp = _ngram_counts(reference, n), _ngram_counts(hypothesis, n)
    matches = sum(min(count, hyp[gram]) for gram, count in ref.items())
    return _f1(matches, sum(ref.values()), sum(hyp.values()))


def _lcs_length(a: Sequence, b: Sequence) -> int:
    """The length of the longest common subsequence of `a` and `b`, bit-parallel over `a`
    (Hyyrö, 2004): one big-integer step per item of `b`."""
    if not a or not b:
        return 0
    masks: dict = {}
    for i, item in enumerate(a):
        masks[item] = masks.get(item, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for item in b:
        u = v & masks.get(item, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - bin(v).count("1")


def rouge_l(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    """ROUGE-L as F1: the longest common subsequence of the two token sequences, over each's
    length (sentence-level, the whole text as one sequence)."""
    return _f1(_lcs_length(reference, hypothesis), len(reference), len(hypothesis))


class _NoWordnet:
    """METEOR's synonym stage, switched off: the matching is exact then stemmed, needs no
    corpus, and is the same on every machine."""

    def synsets(self, word: str) -> list:
        return []


_NO_WORDNET = _NoWordnet()


def meteor(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    """METEOR (Banerjee and Lavie, 2005) with exact and stemmed matching, without the synonym
    stage: the F-mean of unigram precision and recall, recall weighted nine to one, less the
    fragmentation penalty for matches that come in many chunks. 0 to 1."""
    if not reference or not hypothesis:
        return 0.0
    from nltk.translate.meteor_score import single_meteor_score

    return float(single_meteor_score(list(reference), list(hypothesis), wordnet=_NO_WORDNET))


def text_scores(reference: str, hypothesis: str) -> Scores:
    """ROUGE-1, ROUGE-2, ROUGE-L and METEOR of `hypothesis` against `reference`, over
    `tokens` of each. All four are 0 to 1 whatever the hypothesis's length: 1 is the
    reference itself, 0 shares nothing with it. A reference with no tokens raises
    `ValueError`.
    """
    ref, hyp = tokens(reference), tokens(hypothesis)
    if not ref:
        raise ValueError("text scores against a reference with no tokens are undefined")
    return Scores(
        rouge1=rouge_n(ref, hyp, 1),
        rouge2=rouge_n(ref, hyp, 2),
        rougeL=rouge_l(ref, hyp),
        meteor=meteor(ref, hyp),
    )


# the gates (§5.3)


def constant_answer(
    expected: Sequence[Mapping[str, str]], key: Callable[[str], str] = lambda v: v
) -> tuple[dict[str, str] | None, float | None]:
    """The most common expected answer and the share of cases it matches: what a reader scores
    by giving that one answer every time, without reading the case or calling a tool. `key`
    is the answer normaliser the success check compares values through; a tie goes to the answer
    met first. `(None, None)` for no cases."""
    if not expected:
        return None, None
    counts = Counter(tuple(sorted((f, key(v)) for f, v in e.items())) for e in expected)
    top, n = counts.most_common(1)[0]
    return dict(top), n / len(expected)


def rho_passes(rho_total: float, thresholds: Thresholds = THRESHOLDS) -> bool:
    """Target A's retention clause: `rho` at most `rho_max`, inclusive (D16)."""
    return rho_total <= thresholds.rho_max


def binding_passes(
    residual_uplifts: Iterable[float | None], thresholds: Thresholds = THRESHOLDS
) -> bool:
    """Target C: every computed residual uplift at most `residual_uplift_max`, inclusive (D16).
    `None`, a reader below the usable plain-uplift floor, is left out."""
    return all(r <= thresholds.residual_uplift_max for r in residual_uplifts if r is not None)


def repeat_passes(repeat_cer: float, thresholds: Thresholds = THRESHOLDS) -> bool:
    """Gate A's fidelity clause: repeat CER at most `repeat_cer_max`, inclusive (D16)."""
    return repeat_cer <= thresholds.repeat_cer_max


def decode_passes(decode_cers: Sequence[float], thresholds: Thresholds = THRESHOLDS) -> bool:
    """Gate B's clause: the decode CER against the skill at least `decode_cer_min` at every
    stripping rank, inclusive (D16). An empty sequence does not pass."""
    cers = list(decode_cers)
    return bool(cers) and all(value >= thresholds.decode_cer_min for value in cers)


def decoy_passes(decoy_cer: float, thresholds: Thresholds = THRESHOLDS) -> bool:
    """Gate B's decoy clause: the decode CER against the decoy at rank zero at most
    `decoy_cer_max`, inclusive (D16)."""
    return decoy_cer <= thresholds.decoy_cer_max


def spread_passes(spread: float | None, thresholds: Thresholds = THRESHOLDS) -> bool:
    """Gate B's spread clause: the within-token spread at least `within_token_spread_min` of the
    overall spread, inclusive (D16). `None`, a card where no token repeats, does not pass."""
    return spread is not None and spread >= thresholds.within_token_spread_min
