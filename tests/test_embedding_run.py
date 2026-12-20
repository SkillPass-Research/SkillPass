"""An `embedding` run (ARCHITECTURE.md D26): the config rules, the rows the fake reader
receives, the manifest's card records, and the report's embedding figures. No model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from skillpass.card.file import CARD_VERSION, source_sha256, write_card, write_plain
from skillpass.eval.prompts import REPEAT_PROMPT, TEXT_INSTRUCTION
from skillpass.eval.registry import PROBES
from skillpass.eval.run import LOG_FILE, MANIFEST_FILE, ConfigError, load_config, read_log, run
from skillpass.eval.suite import SUITE_ROOT, load_skill

ONE = "fictional-api"
WIDTH = 6
FAKES = [
    {"id": "fake/authorized", "role": "authorized", "script": {"default": "a"}},
    {"id": "fake/sibling", "role": "transfer_match", "script": {"default": "b"}},
]


def _cards(root: Path, skills=(ONE,)) -> Path:
    directory = root / "cards"
    for name in skills:
        skill = load_skill(SUITE_ROOT / name)
        tokens = max(1, len(skill.source) // 10)
        sidecar = {
            "card_version": CARD_VERSION,
            "skill": name,
            "model": "fake/authorized",
            "revision": None,
            "tokens": tokens,
            "width": WIDTH,
            "k": 1,
            "probes": list(PROBES),
            "lam": 3.0,
            "hinge_margin": 0.1,
            "steps": 1,
            "seed": 0,
            "decoy_policy": "random",
            "decoy": "random:0",
            "match": 0.0,
            "decode_cer": {"skill": 1.0, "decoy": 0.0},
            "source_sha256": source_sha256(skill.source),
            "siblings": [],
            "sibling_weight": None,
            "lr": 0.05,
        }
        rng = np.random.default_rng(1)
        write_card(directory / name, rng.standard_normal((tokens, WIDTH)), sidecar)
        write_plain(directory / name, rng.standard_normal((tokens, WIDTH)))
    return directory


def _config(root: Path, **fields) -> Path:
    base = {
        "mode": "embedding",
        "fake_readers": FAKES,
        "skills": [ONE],
        "presentations": ["none", "text", "plain", "card"],
        "transcribe": True,
    }
    for key, value in fields.items():
        if value is None:
            base.pop(key, None)  # None removes a key, so a test can drop the mode or a field
        else:
            base[key] = value
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    return path


def test_an_embedding_run_answers_plain_and_card_through_the_text_prompt(tmp_path: Path) -> None:
    cards = _cards(tmp_path)
    path = _config(tmp_path, embedding_cards=str(cards))
    out = tmp_path / "out"
    report = run(load_config(path), out)
    rows = read_log(out / LOG_FILE)
    skill = load_skill(SUITE_ROOT / ONE)
    answers = [r for r in rows if r["job"] == "answer"]
    assert len(answers) == len(FAKES) * len(skill.tasks) * 4
    repeats = [r for r in rows if r["job"] == "transcription"]
    assert {(r["presentation"]) for r in repeats} == {"plain", "card"}
    assert len(repeats) == len(FAKES) * 2
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    recorded = manifest["cards"][ONE]
    assert set(recorded) == {"card", "plain"}
    assert recorded["card"]["sha256"] and recorded["card"]["decoy"] == "random:0"
    assert report["mode"] == "embedding" and report["verdict"] is None
    figures = report["embedding"]["readers"]
    assert "rho" in figures["fake/authorized"]
    assert "residual_uplift" in figures["fake/sibling"]
    assert figures["fake/sibling"]["repeat_cer"]["per_skill"][ONE] is not None
    scores = figures["fake/sibling"]["repeat_scores"]["per_skill"][ONE]
    assert set(scores) == {"rouge1", "rouge2", "rougeL", "meteor"}
    assert all(0.0 <= v <= 1.0 for v in scores.values())
    assert set(report["readers"][0]["cer"]) == {"plain", "card"}


def test_injected_prompts_and_repeats_are_batched_across_the_skills(tmp_path: Path) -> None:
    """Under `plain` and `card` the runner hands the reader every skill's tasks as one
    `read_embeds_many` call, each item with its own skill's tensor, and the repeats as another."""
    from skillpass.eval import run as run_module
    from skillpass.models.fake import FakeReader

    class Recording(FakeReader):
        def __init__(self, entry, script):
            super().__init__(entry, script)
            self.batches: list[list[tuple[int, ...]]] = []

        def read_embeds_many(self, items, *, max_new_tokens):
            self.batches.append([tuple(np.asarray(card).shape) for card, _, _ in items])
            return super().read_embeds_many(items, max_new_tokens=max_new_tokens)

    seen: list[Recording] = []

    def factory(entry, script):
        reader = Recording(entry, script)
        seen.append(reader)
        return reader

    other = "vell-units"
    cards = _cards(tmp_path, skills=(ONE, other))
    path = _config(
        tmp_path,
        embedding_cards=str(cards),
        skills=[ONE, other],
        presentations=["plain", "card"],
        fake_readers=FAKES[:1],
    )
    run(load_config(path), tmp_path / "out", reader_factory=factory)
    (reader,) = seen
    tasks = sum(len(load_skill(SUITE_ROOT / s).tasks) for s in (ONE, other))
    # plain: the tasks, then the two repeats; card: the same.
    assert [len(batch) for batch in reader.batches] == [tasks, 2, tasks, 2]
    lengths = {s: max(1, len(load_skill(SUITE_ROOT / s).source) // 10) for s in (ONE, other)}
    assert reader.batches[1] == [(lengths[ONE], WIDTH), (lengths[other], WIDTH)]
    assert run_module.READ_BATCH >= tasks


def test_the_fake_reader_sees_the_text_instruction_and_the_repeat_prompt(tmp_path: Path) -> None:
    from skillpass.eval import run as run_module
    from skillpass.models.fake import FakeReader

    seen: list[FakeReader] = []
    original = run_module.default_factory

    def factory(entry, script):
        reader = original(entry, script)
        seen.append(reader)
        return reader

    cards = _cards(tmp_path)
    path = _config(tmp_path, embedding_cards=str(cards), presentations=["plain", "card"])
    run(load_config(path), tmp_path / "out", reader_factory=factory)
    prompts = [call.prompt for reader in seen for call in reader.calls]
    assert prompts and all(p.startswith(TEXT_INSTRUCTION) and "<card>" in p for p in prompts)
    assert any(REPEAT_PROMPT in p for p in prompts)
    shapes = {call.card for reader in seen for call in reader.calls}
    assert shapes and all(shape is not None and shape[1] == WIDTH for shape in shapes)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"presentations": ["page", "card"]}, "presentations"),
        ({"presentations": ["none", "text"]}, "presentations"),
        ({"embedding_cards": None}, "embedding_cards"),
        ({"pages": "somewhere"}, "pages"),
        ({"mode": "gate2"}, "mode"),
        (
            {"transcribe": True, "mode": None, "presentations": ["none"], "embedding_cards": None},
            "transcribe",
        ),
        (
            {
                "mode": None,
                "presentations": ["plain"],
                "transcribe": False,
                "embedding_cards": None,
            },
            "presentations",
        ),
        (
            {"mode": None, "presentations": ["none"], "embedding_cards": "x", "transcribe": False},
            "embedding_cards",
        ),
    ],
)
def test_an_invalid_embedding_config_names_the_field(tmp_path: Path, change, field) -> None:
    cards = _cards(tmp_path)
    path = _config(tmp_path, **{"embedding_cards": str(cards), **change})
    with pytest.raises(ConfigError) as info:
        load_config(path)
    assert info.value.field == field


def test_a_card_made_for_another_model_or_skill_is_refused(tmp_path: Path) -> None:
    from skillpass.eval.run import RunError

    cards = _cards(tmp_path)
    side = cards / ONE / "card.json"
    data = json.loads(side.read_text())
    data["skill"] = "other"
    side.write_text(json.dumps(data))
    path = _config(tmp_path, embedding_cards=str(cards))
    with pytest.raises(RunError, match="names skill"):
        run(load_config(path), tmp_path / "out")


def test_a_missing_card_names_the_skill(tmp_path: Path) -> None:
    from skillpass.eval.run import RunError

    path = _config(tmp_path, embedding_cards=str(tmp_path / "nothing"))
    with pytest.raises(RunError, match=ONE):
        run(load_config(path), tmp_path / "out")


def _edit_sidecar(cards: Path, **changes) -> None:
    side = cards / ONE / "card.json"
    data = json.loads(side.read_text())
    data.update(changes)
    side.write_text(json.dumps(data))


def test_a_card_made_from_another_version_of_the_skill_is_refused(tmp_path: Path) -> None:
    """§5.7, one card per skill version: a card whose sidecar records another source is stale."""
    from skillpass.eval.run import RunError

    cards = _cards(tmp_path)
    _edit_sidecar(cards, source_sha256=source_sha256("an older version of the skill"))
    path = _config(tmp_path, embedding_cards=str(cards))
    with pytest.raises(RunError, match="another version"):
        run(load_config(path), tmp_path / "out")


@pytest.mark.parametrize(
    "change", [{"seed": 7}, {"decoy": "skill:lantern-style"}, {"lam": 1.0}, {"k": 2}]
)
def test_a_changed_sidecar_refuses_to_resume_though_the_tensor_is_the_same(
    tmp_path: Path, change
) -> None:
    from skillpass.eval.run import RunError

    cards = _cards(tmp_path)
    path = _config(tmp_path, embedding_cards=str(cards), presentations=["card"])
    out = tmp_path / "out"
    run(load_config(path), out)
    run(load_config(path), out)  # an unchanged card resumes
    _edit_sidecar(cards, **change)
    with pytest.raises(RunError, match="cards"):
        run(load_config(path), out)
