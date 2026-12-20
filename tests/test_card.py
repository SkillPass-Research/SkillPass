"""The embedding card's parts that need no model: the file, the decoy policies, the hinge and
the probe check (ARCHITECTURE.md §5.1, §5.7, D27, D29). The optimiser's tests, which need
`torch`, carry the `gpu` marker and run on the owner's machine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from skillpass.card import decoy
from skillpass.card.file import (
    CARD_FILE,
    CARD_VERSION,
    PLAIN_FILE,
    SIDECAR_FIELDS,
    SIDECAR_FILE,
    read_card,
    read_plain,
    save_file,
    write_card,
    write_plain,
)
from skillpass.card.objective import check_probes, hinge
from skillpass.eval import registry
from skillpass.eval.registry import PROBES
from skillpass.eval.suite import SUITE_ROOT, load_skill


def _sidecar(tokens: int, width: int) -> dict:
    return {
        "card_version": CARD_VERSION,
        "skill": "fictional-api",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "abc",
        "tokens": tokens,
        "width": width,
        "k": 1,
        "probes": list(PROBES),
        "lam": 3.0,
        "hinge_margin": 0.1,
        "steps": 600,
        "seed": 0,
        "decoy_policy": "skill",
        "decoy": "skill:lantern-style",
        "match": 0.007,
        "decode_cer": {"skill": 0.81, "decoy": 0.04},
        "source_sha256": "0" * 64,
        "siblings": [],
        "sibling_weight": None,
        "lr": 0.05,
    }


def test_a_card_round_trips_as_float16_with_its_sidecar(tmp_path: Path) -> None:
    tensor = np.random.default_rng(0).standard_normal((5, 8)).astype(np.float32)
    path = write_card(tmp_path, tensor, _sidecar(5, 8))
    assert path.name == CARD_FILE and (tmp_path / SIDECAR_FILE).is_file()
    card = read_card(tmp_path)
    assert card.tensor.dtype == np.float16 and card.tokens == 5 and card.width == 8
    np.testing.assert_allclose(card.tensor.astype(np.float32), tensor, atol=2e-3)
    assert card.sidecar["decoy"] == "skill:lantern-style"


@pytest.mark.parametrize("missing", SIDECAR_FIELDS)
def test_a_sidecar_missing_a_field_is_refused(tmp_path: Path, missing: str) -> None:
    sidecar = _sidecar(2, 3)
    del sidecar[missing]
    with pytest.raises(ValueError, match="lacks"):
        write_card(tmp_path, np.zeros((2, 3)), sidecar)


def test_a_sidecar_that_disagrees_with_the_tensor_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sidecar says"):
        write_card(tmp_path, np.zeros((2, 3)), _sidecar(3, 3))


def test_the_sidecar_carries_the_decode_cer_and_not_distance() -> None:
    """§5.1 step 4 records the decode CER; distance from the original is no figure (D27)."""
    assert "decode_cer" in SIDECAR_FIELDS and "source_sha256" in SIDECAR_FIELDS
    assert "distance_over_margin" not in SIDECAR_FIELDS


def test_a_float32_card_or_plain_tensor_is_refused_on_read(tmp_path: Path) -> None:
    """§5.7: a card is float16; a file holding float32 is not one, whoever wrote it."""
    tensor = np.zeros((2, 3), dtype=np.float32)
    write_card(tmp_path, tensor, _sidecar(2, 3))
    write_plain(tmp_path, tensor)
    assert read_card(tmp_path).tensor.dtype == np.float16
    assert read_plain(tmp_path).dtype == np.float16
    save_file({"card": tensor}, tmp_path / CARD_FILE)
    with pytest.raises(ValueError, match="float16"):
        read_card(tmp_path)
    save_file({"plain": tensor}, tmp_path / PLAIN_FILE)
    with pytest.raises(ValueError, match="float16"):
        read_plain(tmp_path)


@pytest.mark.parametrize(
    "args",
    [
        ["--decoy", "fictional-api"],
        ["--decoy", "lantern-style", "--sibling", "Qwen/Qwen2.5-VL-3B-Instruct"],
        ["--decoy", "lantern-style", "--sibling", "gpt-4o-mini"],
    ],
)
def test_the_cli_refuses_a_self_decoy_or_a_sibling_of_another_width(
    tmp_path: Path, args: list[str], capsys
) -> None:
    """Refused before any model loads: a skill as its own decoy leaves no wrong token to be
    nearer to (D27), and only §4.3's same-width siblings can consume the card."""
    from skillpass.card.__main__ import main

    out = tmp_path / "card"
    assert main(["--skill", "fictional-api", *args, "--out", str(out)]) == 2
    assert not out.exists()
    assert "card:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], list(registry.CARD_DEFAULT_SIBLINGS)),
        (["--no-sibling"], []),
        (["--sibling", "Qwen/Qwen2.5-7B"], ["Qwen/Qwen2.5-7B"]),
    ],
)
def test_the_cli_turns_the_card_against_the_registry_default_unless_told_otherwise(
    tmp_path: Path, monkeypatch, args: list[str], expected: list[str]
) -> None:
    """With no `--sibling` the card is turned against `CARD_DEFAULT_SIBLINGS`, `--no-sibling`
    turns it against none, and a named sibling replaces the default. `make_card` is stubbed, so
    no model loads; the readers it is handed are built and never loaded."""
    import skillpass.card.__main__ as cli

    seen: dict = {}

    def fake_make_card(authorized, skill, decoy, out, **kwargs):
        seen.update(kwargs, authorized=authorized.entry.reader_id)
        return SimpleNamespace(
            card_dir=out,
            optimised=SimpleNamespace(match=0.0),
            sidecar={"decode_cer": {"skill": 1.0, "decoy": 0.0}},
        )

    monkeypatch.setattr(cli, "make_card", fake_make_card)
    out = tmp_path / "card"
    argv = ["--skill", "fictional-api", "--decoy", "lantern-style", *args, "--out", str(out)]
    assert cli.main(argv) == 0
    assert seen["authorized"] == registry.AUTHORIZED.reader_id
    assert [r.entry.reader_id for r in seen["sibling_readers"]] == expected
    assert seen["sibling_weight"] == registry.CARD_SIBLING_WEIGHT
    assert seen["lr"] == registry.CARD_LR


def test_a_sidecar_without_its_learning_rate_is_refused_on_read(tmp_path: Path) -> None:
    """A card whose sidecar predates `lr` cannot be reproduced from it; it is made again."""
    write_card(tmp_path, np.zeros((2, 3)), _sidecar(2, 3))
    side = json.loads((tmp_path / SIDECAR_FILE).read_text(encoding="utf-8"))
    del side["lr"]
    (tmp_path / SIDECAR_FILE).write_text(json.dumps(side), encoding="utf-8")
    with pytest.raises(ValueError, match="lr"):
        read_card(tmp_path)


def test_every_setting_the_resume_guard_records_is_a_required_sidecar_field() -> None:
    """The run's manifest records these from the sidecar; none may be recorded as missing."""
    from skillpass.eval.run import EMBEDDING_GUARD_KEYS

    assert set(EMBEDDING_GUARD_KEYS) <= set(SIDECAR_FIELDS)


def test_reading_an_empty_directory_names_the_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=CARD_FILE):
        read_card(tmp_path)


def test_the_skill_and_text_policies_align_and_cycle_to_length(tmp_path: Path) -> None:
    tokenise = lambda text: [ord(c) for c in text]  # noqa: E731
    ids = decoy.decoy_ids("skill", 7, tokenise=tokenise, source="abc")
    assert ids.tolist() == [97, 98, 99, 97, 98, 99, 97]
    path = tmp_path / "prose.txt"
    path.write_text("xy", encoding="utf-8")
    assert decoy.decoy_ids("text", 3, tokenise=tokenise, path=path).tolist() == [120, 121, 120]
    assert decoy.decoy_ids("skill", 2, tokenise=tokenise, source="abcdef").tolist() == [97, 98]


def test_the_random_policy_is_seeded_and_inside_the_vocabulary() -> None:
    a = decoy.decoy_ids("random", 50, vocab_size=10, seed=3)
    b = decoy.decoy_ids("random", 50, vocab_size=10, seed=3)
    assert a.tolist() == b.tolist() and a.min() >= 0 and a.max() < 10
    assert decoy.decoy_ids("random", 50, vocab_size=10, seed=4).tolist() != a.tolist()


def test_a_decoy_without_what_its_policy_needs_is_refused() -> None:
    with pytest.raises(ValueError, match="policy"):
        decoy.decoy_ids("shuffle", 3, vocab_size=5)
    with pytest.raises(ValueError, match="tokeniser"):
        decoy.decoy_ids("skill", 3, source="abc")
    with pytest.raises(ValueError, match="no tokens"):
        decoy.align([], 3)


def test_the_hinge_is_zero_past_the_decoy_and_grows_towards_the_original() -> None:
    originals = np.array([[0.0, 0.0], [0.0, 0.0]])
    decoys = np.array([[1.0, 0.0], [1.0, 0.0]])
    margins = np.array([1.0, 1.0])
    at_decoy = hinge(decoys, originals, decoys, margins, 0.1)
    assert np.all(at_decoy == 0.0)
    midway = hinge(np.array([[0.5, 0.0], [0.5, 0.0]]), originals, decoys, margins, 0.1)
    np.testing.assert_allclose(midway, 0.1)
    at_original = hinge(originals, originals, decoys, margins, 0.1)
    np.testing.assert_allclose(at_original, 1.1)


def test_the_registry_probes_are_not_suite_tasks_and_a_task_is_refused() -> None:
    skill = load_skill(SUITE_ROOT / "fictional-api")
    check_probes(PROBES, [skill])
    with pytest.raises(ValueError, match="suite task"):
        check_probes([skill.tasks[0].text], [skill])


def test_the_card_file_is_the_standard_safetensors_layout(tmp_path: Path) -> None:
    """The numpy writer produces the standard layout: an 8-byte little-endian header length, a
    JSON header padded to a multiple of 8 bytes, then the tensor's bytes where the header's
    offsets say, as float16."""
    import json
    import struct

    tensor = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    path = write_card(tmp_path, tensor, _sidecar(3, 4))
    data = path.read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    assert (8 + length) % 8 == 0
    header = json.loads(data[8 : 8 + length])
    assert header["card"]["dtype"] == "F16" and header["card"]["shape"] == [3, 4]
    start, end = header["card"]["data_offsets"]
    assert end - start == 3 * 4 * 2 and len(data) == 8 + length + end
    held = np.frombuffer(data[8 + length + start : 8 + length + end], dtype="<f2").reshape(3, 4)
    np.testing.assert_array_equal(held, tensor.astype(np.float16))


@pytest.mark.gpu
def test_the_safetensors_library_reads_the_card_file(tmp_path: Path) -> None:
    """The library is in the gpu group, so this runs on the owner's machine."""
    library = pytest.importorskip("safetensors.numpy", reason="install the gpu group")
    tensor = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    path = write_card(tmp_path, tensor, _sidecar(3, 4))
    got = library.load_file(str(path))["card"]
    np.testing.assert_array_equal(got, read_card(tmp_path).tensor)
