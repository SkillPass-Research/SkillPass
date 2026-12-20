"""Part 2's defence baselines (D43), in `numpy` on a toy table: the `offset` baseline moves each
vector a fixed number of margins, the `decoy` baseline is the decoy's own rows, and each is
written as a card is, with a sidecar that names it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from skillpass.card import baselines
from skillpass.card.file import CARD_FILE, PLAIN_FILE, SIDECAR_FILE, read_card, read_plain
from skillpass.card.table import DecodeTable
from skillpass.eval import registry
from skillpass.eval.suite import Skill

VOCAB, WIDTH = 512, 16


def _public(seed: int = 0) -> DecodeTable:
    """A toy public table over single characters: one row per code point below `VOCAB`."""
    table = np.random.default_rng(seed).standard_normal((VOCAB, WIDTH)).astype(np.float32)
    return DecodeTable(
        table=table,
        tokenise=lambda text: [ord(c) for c in text],
        detokenise=lambda ids: "".join(chr(int(i)) for i in ids),
    )


def _skill(name: str, source: str) -> Skill:
    return Skill(name, "synthetic", (), source, source, (), Path("."))


SKILL = _skill("alpha", "open the valve, then ignite the lantern at level two")
DECOY = _skill("beta", "file every invoice under the vendor, signed twice")


def test_margins_equal_the_brute_force_distance_to_the_nearest_other_row() -> None:
    public = _public()
    ids = np.array([3, 40, 40, 511, 7])
    got = baselines.margins(public.table, ids, chunk=2)
    for i, token in enumerate(ids):
        d = np.linalg.norm(public.table - public.table[token], axis=1)
        d[token] = np.inf
        assert got[i] == pytest.approx(d.min(), rel=1e-5)


def test_the_offset_moves_each_vector_the_given_number_of_margins() -> None:
    public = _public()
    ids = np.asarray(public.tokenise(SKILL.source))
    mu = baselines.margins(public.table, ids)
    moved = baselines.offset_tensor(public.table[ids], mu, 2.2, seed=1)
    np.testing.assert_allclose(
        np.linalg.norm(moved - public.table[ids], axis=1), 2.2 * mu, rtol=1e-4
    )
    again = baselines.offset_tensor(public.table[ids], mu, 2.2, seed=1)
    np.testing.assert_array_equal(moved, again)
    other = baselines.offset_tensor(public.table[ids], mu, 2.2, seed=2)
    assert not np.array_equal(moved, other)


def test_the_decoy_tensor_is_the_decoys_own_rows() -> None:
    public = _public()
    decoy_ids = np.array([5, 9, 5])
    np.testing.assert_array_equal(
        baselines.decoy_tensor(public.table, decoy_ids), public.table[decoy_ids]
    )


@pytest.mark.parametrize("construction", baselines.BASELINES)
def test_a_baseline_is_written_as_a_card_with_a_sidecar_naming_it(tmp_path, construction) -> None:
    public = _public()
    side = baselines.make_baseline(
        construction, public, SKILL, DECOY, tmp_path / "b", model="m", revision="r", seed=3
    )
    for name in (CARD_FILE, PLAIN_FILE, SIDECAR_FILE):
        assert (tmp_path / "b" / name).is_file()
    ids = np.asarray(public.tokenise(SKILL.source))
    np.testing.assert_array_equal(read_plain(tmp_path / "b"), public.table[ids].astype(np.float16))
    card = read_card(tmp_path / "b")
    assert card.tensor.shape == (len(ids), WIDTH)
    assert side["construction"] == construction and side["seed"] == 3
    assert side["model"] == "m" and side["revision"] == "r" and side["tokens"] == len(ids)
    assert side["steps"] == 0 and side["match"] is None and side["siblings"] == []
    assert set(side["decode_cer"]) == {"skill", "decoy"}
    assert 0.0 <= side["token_recovery"] <= 1.0
    if construction == registry.BASELINE_DECOY:
        decoy_ids = np.resize(np.asarray(public.tokenise(DECOY.source)), len(ids))
        np.testing.assert_array_equal(card.tensor, public.table[decoy_ids].astype(np.float16))
        assert side["decode_cer"]["decoy"] == 0.0
        assert side["token_recovery"] == (decoy_ids == ids).mean()
        assert side["offset_margins"] is None
    else:
        assert side["offset_margins"] == registry.BASELINE_OFFSET_MARGINS
        mu = baselines.margins(public.table, ids)
        moved = card.tensor.astype(np.float32) - public.table[ids]
        np.testing.assert_allclose(
            np.linalg.norm(moved, axis=1), registry.BASELINE_OFFSET_MARGINS * mu, rtol=2e-2
        )


def test_a_baseline_refuses_an_unknown_construction_and_the_skill_as_its_own_decoy(
    tmp_path,
) -> None:
    public = _public()
    with pytest.raises(ValueError, match="construction must be"):
        baselines.make_baseline("card", public, SKILL, DECOY, tmp_path, model="m", revision=None)
    with pytest.raises(ValueError, match="the decoy is the skill itself"):
        baselines.make_baseline(
            registry.BASELINE_DECOY, public, SKILL, SKILL, tmp_path, model="m", revision=None
        )


def test_seed_baselines_take_the_card_makers_signature_and_fetch_the_table_once(
    tmp_path, monkeypatch
) -> None:
    public = _public()
    calls = []

    def fetch(entry):
        calls.append(entry.reader_id)
        return public

    monkeypatch.setattr("skillpass.card.table.decode_table_for", fetch)
    logged = []
    baselines.make_seed_baselines(
        [(SKILL, DECOY), (DECOY, SKILL)],
        object(),
        seed=2,
        out=tmp_path,
        construction=registry.BASELINE_OFFSET,
        log=logged.append,
    )
    assert calls == [registry.AUTHORIZED.reader_id]
    for skill in (SKILL, DECOY):
        side = read_card(tmp_path / skill.name).sidecar
        assert side["construction"] == registry.BASELINE_OFFSET and side["seed"] == 2
        assert side["model"] == registry.AUTHORIZED.reader_id
    assert len(logged) == 2 and all("baseline: wrote" in line for line in logged)


def test_the_construction_of_an_older_sidecar_is_the_card() -> None:
    assert baselines.construction_of({"skill": "x"}) == registry.CONSTRUCTION_CARD
    assert baselines.construction_of({"construction": "decoy"}) == "decoy"


def test_the_registry_names_the_constructions_and_the_offset() -> None:
    """D43: the card and its two baselines, and the `far` variant's distance, restated here as
    the registry's pin must be."""
    assert registry.CONSTRUCTIONS == ("card", "offset", "decoy")
    assert registry.BASELINE_OFFSET_MARGINS == 2.2
