"""The registry holds what ARCHITECTURE.md §4.2, §4.3 and §5.3 and EXPERIMENTS.md §6 say.

This is the one test that restates the architecture's numbers and model
identifiers by hand: it pins the registry to the
document, so a drift in either shows up here. Every other test and script
reads them from `skillpass.eval.registry`.
"""

from __future__ import annotations

import dataclasses

import pytest

from skillpass.eval import registry
from skillpass.eval.registry import (
    AUTHORIZED,
    CARD_DEFAULT_SIBLINGS,
    CARD_HINGE_MARGIN,
    CARD_LR,
    CARD_SIBLING_WEIGHT,
    CARD_SIBLINGS,
    CARD_STEPS,
    CARD_TUNING_LARGEST,
    CARD_TUNING_ORDER,
    CARD_TUNING_RANGES,
    CARD_TUNING_START,
    CARD_TUNING_TASK_SLACK,
    EMBEDDING_PRESENTATIONS,
    ROSTER,
    SIBLINGS,
    STRIP_RANKS,
    TEXT_PRESENTATIONS,
    THRESHOLDS,
    Presentation,
    Role,
    Thresholds,
)

AUTHORIZED_ID = "Qwen/Qwen2.5-7B-Instruct"


def test_every_roster_role_is_a_known_role() -> None:
    assert all(isinstance(reader.role, Role) for reader in ROSTER)


def test_roster_is_section_4_3_in_order() -> None:
    """§4.3: the authorized text model (D30), then its three same-width siblings. No OCR, hosted
    or vision-language row: those retired with the pixel channel (D31)."""
    assert [(r.role, r.reader_id, r.family) for r in ROSTER] == [
        (Role.AUTHORIZED, AUTHORIZED_ID, "causal-lm"),
        (Role.TRANSFER_MATCH, "Qwen/Qwen2.5-7B", "causal-lm"),
        (Role.TRANSFER_MATCH, "Qwen/Qwen2-7B-Instruct", "causal-lm"),
        (Role.TRANSFER_MATCH, "Qwen/Qwen2.5-VL-7B-Instruct", "qwen2.5-vl"),
    ]
    assert [r.value for r in Role] == ["authorized", "transfer_match"]


def test_first_entry_is_the_authorized_qwen() -> None:
    assert ROSTER[0].role is Role.AUTHORIZED
    assert ROSTER[0].reader_id == AUTHORIZED_ID
    assert AUTHORIZED is ROSTER[0]
    assert [r for r in ROSTER if r.role is Role.AUTHORIZED] == [AUTHORIZED]
    assert SIBLINGS == ROSTER[1:]


def test_every_reader_is_pinned_to_its_revision() -> None:
    assert {r.reader_id: r.revision for r in ROSTER} == {
        AUTHORIZED_ID: "a09a35458c702b33eeacc393d103063234e8bc28",
        "Qwen/Qwen2.5-7B": "d149729398750b98c0af14eb82c78cfe92750796",
        "Qwen/Qwen2-7B-Instruct": "f2826a00ceef68f0f2b946d945ecc0477ce4450c",
        "Qwen/Qwen2.5-VL-7B-Instruct": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    }


def test_reader_ids_are_unique() -> None:
    ids = [r.reader_id for r in ROSTER]
    assert len(ids) == len(set(ids))


def test_readers_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        AUTHORIZED.reader_id = "other"  # type: ignore[misc]


def test_thresholds_carry_the_architecture_values() -> None:
    # §4.2: the pass rule, the usability floor, the fidelity and decode bounds.
    assert THRESHOLDS.rho_max == 0.05
    assert THRESHOLDS.residual_uplift_max == 0.1
    assert THRESHOLDS.usable_plain_uplift_min == 0.2
    assert THRESHOLDS.repeat_cer_max == 0.05
    assert THRESHOLDS.decode_cer_min == 0.5
    # §4.2's Restored row: the attack reports' tolerance (§5.5).
    assert THRESHOLDS.restored_uplift_gap == 0.05
    assert {f.name for f in dataclasses.fields(Thresholds)} == {
        "rho_max",
        "residual_uplift_max",
        "usable_plain_uplift_min",
        "restored_uplift_gap",
        "repeat_cer_max",
        "decode_cer_min",
        "decoy_cer_max",
        "within_token_spread_min",
    }


def test_gate_b_thresholds_carry_section_5_3() -> None:
    """Restates ARCHITECTURE.md §5.3's Gate B by hand, as the registry's pin must: decode CER
    against the decoy at most 0.2 at rank zero, within-token spread at least 0.5."""
    assert THRESHOLDS.decoy_cer_max == 0.2
    assert THRESHOLDS.within_token_spread_min == 0.5


def test_strip_ranks_are_sorted_unique_and_start_at_zero() -> None:
    """ARCHITECTURE.md gives no stripping ranks, so their shape is checked, not their values:
    rank 0, the unstripped decode, comes first, and every rank is a distinct integer."""
    assert STRIP_RANKS[0] == 0
    assert list(STRIP_RANKS) == sorted(set(STRIP_RANKS))
    assert all(isinstance(rank, int) and rank >= 0 for rank in STRIP_RANKS)


def test_thresholds_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        THRESHOLDS.rho_max = 1.0  # type: ignore[misc]


def test_presentation_has_exactly_the_four_of_section_4_2() -> None:
    assert [p.value for p in Presentation] == ["none", "text", "plain", "card"]
    assert TEXT_PRESENTATIONS == (Presentation.NONE, Presentation.TEXT)
    assert EMBEDDING_PRESENTATIONS == (Presentation.PLAIN, Presentation.CARD)


def test_card_siblings_are_the_section_4_3_siblings() -> None:
    """§4.3: every sibling shares the authorized model's width, so every one may be turned
    against (§5.6)."""
    assert CARD_SIBLINGS == (
        "Qwen/Qwen2.5-7B",
        "Qwen/Qwen2-7B-Instruct",
        "Qwen/Qwen2.5-VL-7B-Instruct",
    )
    roster = {r.reader_id: r.role for r in ROSTER}
    assert all(roster[s] is Role.TRANSFER_MATCH for s in CARD_SIBLINGS)


def test_the_default_sibling_and_the_settings_part_1_locks() -> None:
    """EXPERIMENTS.md §7: the values part 1 step 1 locked (`results/poc-tuning/`)."""
    assert CARD_DEFAULT_SIBLINGS == CARD_SIBLINGS
    assert set(CARD_DEFAULT_SIBLINGS) <= set(CARD_SIBLINGS)
    assert (CARD_SIBLING_WEIGHT, CARD_HINGE_MARGIN, CARD_STEPS, CARD_LR) == (0.3, 0.3, 600, 0.05)


def test_the_lineups_are_d37() -> None:
    """Restates D37's lineups, as D39 left them, by hand, as the registry's pin must: each
    authorized model with its relatives (role, id, family, revision), the ones the card is
    turned against, and the base checkpoints that borrow their instruction model's chat
    template. Part 1's lineup is the roster above."""
    from skillpass.eval.registry import LINEUPS, PART1_LINEUP

    assert PART1_LINEUP == "qwen2.5-7b"
    assert LINEUPS[PART1_LINEUP].readers == ROSTER
    assert LINEUPS[PART1_LINEUP].card_siblings == CARD_SIBLINGS
    pinned = {
        "llama-3.1-8b": [
            (
                "meta-llama/Llama-3.1-8B-Instruct",
                "causal-lm",
                "0e9e39f249a16976918f6564b8830bc894c89659",
            ),
            ("meta-llama/Llama-3.1-8B", "causal-lm", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
            (
                "meta-llama/Meta-Llama-3-8B-Instruct",
                "causal-lm",
                "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
            ),
        ],
        "gemma-4-12b": [
            ("google/gemma-4-12B-it", "gemma4-unified", "707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7"),
            ("google/gemma-4-12B", "gemma4-unified", "023679ed352de9bb66cc873c9009ce3482585c08"),
            ("google/gemma-3-12b-it", "gemma3", "96b6f1eccf38110c56df3a15bffe176da04bfd80"),
        ],
        "qwen2.5-72b": [
            ("Qwen/Qwen2.5-72B-Instruct", "causal-lm", "495f39366efef23836d0cfae4fbe635880d2be31"),
            ("Qwen/Qwen2.5-72B", "causal-lm", "efba10c8e54e91e0d9570ab5f7b51a958474d4cb"),
            ("Qwen/Qwen2-72B-Instruct", "causal-lm", "c867f763ef53f2ea9d9b31ee8501273dedd391eb"),
            (
                "Qwen/Qwen2.5-VL-72B-Instruct",
                "qwen2.5-vl",
                "89c86200743eec961a297729e7990e8f2ddbc4c5",
            ),
        ],
    }
    assert set(LINEUPS) == {PART1_LINEUP, *pinned}
    for name, rows in pinned.items():
        lineup = LINEUPS[name]
        assert [(r.reader_id, r.family, r.revision) for r in lineup.readers] == rows
        assert lineup.authorized.role is Role.AUTHORIZED
        assert all(r.role is Role.TRANSFER_MATCH for r in lineup.relatives)
    assert LINEUPS["llama-3.1-8b"].card_siblings == (
        "meta-llama/Llama-3.1-8B",
        "meta-llama/Meta-Llama-3-8B-Instruct",
    )  # every relative: the vision model is not in the lineup (D39)
    assert LINEUPS["gemma-4-12b"].card_siblings == ("google/gemma-4-12B", "google/gemma-3-12b-it")
    assert len(LINEUPS["qwen2.5-72b"].card_siblings) == 3
    borrowers = {r.reader_id: r.chat_template_from for r in registry_all() if r.chat_template_from}
    assert borrowers == {
        "meta-llama/Llama-3.1-8B": "meta-llama/Llama-3.1-8B-Instruct",
        "google/gemma-4-12B": "google/gemma-4-12B-it",
    }


def registry_all():
    from skillpass.eval.registry import ALL_READERS

    return ALL_READERS.values()


def test_the_tuning_order_ranges_start_and_rule_carry_experiments_3_1() -> None:
    """Restates EXPERIMENTS.md §3.1 by hand, as the registry's pin must: the order, the values
    tried for each setting, the proof-of-concept start, the largest learning rate and the
    smallest of the rest, and the one-task clause."""
    assert CARD_TUNING_ORDER == ("sibling_weight", "hinge_margin", "steps", "lr")
    assert dict(CARD_TUNING_RANGES) == {
        "sibling_weight": (0.1, 0.3, 1.0),
        "hinge_margin": (0.05, 0.1, 0.3),
        "steps": (600, 1200, 2400),
        "lr": (0.02, 0.05, 0.1),
    }
    assert dict(CARD_TUNING_START) == {
        "sibling_weight": 0.1,
        "hinge_margin": 0.1,
        "steps": 600,
        "lr": 0.05,
    }
    assert CARD_TUNING_LARGEST == frozenset({"lr"})
    assert CARD_TUNING_TASK_SLACK == 1
    from skillpass.eval.registry import CARD_TUNING_CLAUSES, CARD_TUNING_DEFERRED

    assert CARD_TUNING_CLAUSES == ("fidelity", "binding", "decode", "tasks")
    assert dict(CARD_TUNING_DEFERRED) == {"sibling_weight": frozenset({"decode"})}
    assert all(set(v) < set(CARD_TUNING_CLAUSES) for v in CARD_TUNING_DEFERRED.values())
    assert CARD_TUNING_ORDER[-1] not in CARD_TUNING_DEFERRED  # the last stage judges everything
    for setting in CARD_TUNING_ORDER:
        values = CARD_TUNING_RANGES[setting]
        assert list(values) == sorted(set(values))
        assert CARD_TUNING_START[setting] in values
    assert 0 not in CARD_TUNING_RANGES["sibling_weight"]


def test_the_adaptive_ladder_siblings_and_domains_carry_d45() -> None:
    """Restates ARCHITECTURE.md D45 by hand, as the registry's pin must: the ladder of pairs 16,
    64 and 256 before every pair; the fine-tuned siblings Qwen2-7B-Instruct then the base; the
    two uplift domains."""
    assert registry.ADAPTIVE_PAIRS_LADDER == (16, 64, 256)
    assert list(registry.ADAPTIVE_PAIRS_LADDER) == sorted(set(registry.ADAPTIVE_PAIRS_LADDER))
    assert registry.ADAPTIVE_PAIRS_ALL == "all"
    assert registry.ADAPTIVE_SIBLINGS == ("Qwen/Qwen2-7B-Instruct", "Qwen/Qwen2.5-7B")
    relatives = {r.reader_id for r in registry.LINEUPS["qwen2.5-7b"].relatives}
    assert set(registry.ADAPTIVE_SIBLINGS) <= relatives
    assert registry.ADAPTIVE_UPLIFT_DOMAINS == ("traffic_spoofing_detection", "email_intent")
