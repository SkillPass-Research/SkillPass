"""The reader protocol, the factory and the fake reader, on CPU.

Nothing here loads a model or imports `torch`: the factory builds every
open reader without loading it, and the one test that reaches a wrapper's
`read` hides `torch` first, so it fails the same way on every machine.
"""

from __future__ import annotations

import subprocess
import sys

import httpx
import numpy as np
import pytest

from skillpass.eval import registry
from skillpass.models import Reader, ReaderError, base, hf, make_reader
from skillpass.models.fake import CARD_MARK, DEFAULT, Call, FakeReader

FAKE = registry.Reader(role=registry.Role.TRANSFER_MATCH, reader_id="fake", family="fake", notes="")
SCRIPT = {"twf_greet": "first", "Task:": "second", DEFAULT: "fallback"}


def _fake(script: dict[str, str] = SCRIPT) -> FakeReader:
    reader = make_reader(FAKE, script=script)
    assert isinstance(reader, FakeReader)
    return reader


# the factory


def test_factory_builds_a_fake_for_a_fake_entry() -> None:
    reader = _fake()
    assert isinstance(reader, Reader)


def test_factory_refuses_a_script_for_any_other_family() -> None:
    with pytest.raises(ReaderError, match="script is accepted only"):
        make_reader(registry.AUTHORIZED, script=SCRIPT)


def test_unknown_family_raises_reader_error_naming_it() -> None:
    entry = registry.Reader(registry.Role.TRANSFER_MATCH, "someone/mystery", "mystery", "")
    with pytest.raises(ReaderError, match="'mystery'") as raised:
        make_reader(entry)
    assert raised.value.reader_id == "someone/mystery"


def test_every_lineup_family_has_a_transformers_wrapper() -> None:
    assert {r.family for r in registry.ALL_READERS.values()} == base.HF_FAMILIES
    assert set(hf.READERS) == base.HF_FAMILIES


def test_the_new_families_load_through_their_checkpoints_classes() -> None:
    """D37: each multimodal checkpoint is read as a text model through its own class."""
    assert hf.READERS["gemma3"].model_class == "Gemma3ForConditionalGeneration"
    assert hf.READERS["gemma4-unified"].model_class == "Gemma4UnifiedForConditionalGeneration"


def test_a_reader_built_for_its_first_blocks_says_so_and_the_device_map_is_read(
    monkeypatch,
) -> None:
    reader = hf.build(registry.AUTHORIZED, blocks=1)
    assert reader.blocks == 1 and hf.build(registry.AUTHORIZED).blocks is None
    monkeypatch.setenv(hf.DEVICE_MAP_VARIABLE, "auto")
    assert hf.build(registry.AUTHORIZED).identity()["device"] == "auto"


@pytest.mark.parametrize("entry", list(registry.ALL_READERS.values()), ids=lambda e: e.reader_id)
def test_every_roster_entry_builds_without_loading(entry: registry.Reader) -> None:
    reader = make_reader(entry)
    assert isinstance(reader, Reader)
    assert isinstance(reader, hf.READERS[entry.family])
    assert reader._model is None
    identity = reader.identity()
    assert tuple(identity) == base.IDENTITY_KEYS
    assert all(isinstance(value, str) for value in identity.values())
    assert identity["reader_id"] == entry.reader_id
    assert identity["family"] == entry.family
    assert identity["kind"] == "hf"
    assert identity["revision"] == entry.revision
    assert (identity["dtype"], identity["device"]) == ("bfloat16", "cuda")


def test_the_vision_model_s_language_side_loads_through_its_own_class() -> None:
    """§4.3, D30: the vision checkpoint is read as a text model; its wrapper names the
    checkpoint's class and nothing else about it differs."""
    entry = next(r for r in registry.ROSTER if r.family == "qwen2.5-vl")
    assert hf.READERS["qwen2.5-vl"].model_class == "Qwen2_5_VLForConditionalGeneration"
    assert hf.READERS["causal-lm"].model_class == "AutoModelForCausalLM"
    assert type(make_reader(entry)) is hf.Qwen25VLReader


def test_building_every_roster_reader_imports_nothing_heavy() -> None:
    # A fresh interpreter, so another test's imports cannot hide one.
    code = (
        "import sys\n"
        "from skillpass.eval import registry\n"
        "from skillpass.models import make_reader\n"
        "readers = [make_reader(e) for e in registry.ROSTER]\n"
        "[r.identity() for r in readers]\n"
        "heavy = ('torch', 'transformers', 'accelerate')\n"
        "print(sorted(m for m in heavy if m in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_importing_the_package_imports_no_wrapper() -> None:
    code = (
        "import sys\n"
        "import skillpass.models\n"
        "wrappers = ('skillpass.models.hf', 'skillpass.models.fake')\n"
        "print(sorted(m for m in wrappers if m in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


# the fake


def test_fake_answers_with_the_first_matching_key_in_insertion_order() -> None:
    reader = _fake()
    assert reader.read("Task: which call is twf_greet?", max_new_tokens=8) == "first"
    assert reader.read("Task: anything else", max_new_tokens=8) == "second"
    reordered = _fake({"Task:": "second", "twf_greet": "first", DEFAULT: "fallback"})
    assert reordered.read("Task: which call is twf_greet?", max_new_tokens=8) == "second"


def test_fake_falls_back_to_the_default_and_never_matches_it_as_a_substring() -> None:
    reader = _fake({"twf_greet": "first", DEFAULT: "fallback"})
    assert reader.read("the default answer, please", max_new_tokens=8) == "fallback"


@pytest.mark.parametrize("script", [None, {"twf_greet": "first"}])
def test_fake_without_a_default_raises(script: dict[str, str] | None) -> None:
    with pytest.raises(ReaderError, match="'default'"):
        make_reader(FAKE, script=script)


def test_fake_logs_every_call() -> None:
    reader = _fake()
    reader.read("Task: one", max_new_tokens=512)
    reader.read("Task: two", max_new_tokens=2048)
    assert reader.calls == [
        Call(prompt="Task: one", max_new_tokens=512),
        Call(prompt="Task: two", max_new_tokens=2048),
    ]
    assert reader.last_finish_reason == "stop"


def test_the_batched_calls_loop_over_the_single_ones_by_default() -> None:
    """A reader without a batch of its own answers `read_many` and `read_embeds_many` one
    prompt at a time, in order, with one finish reason per prompt."""
    reader = _fake()
    assert reader.read_many([], max_new_tokens=8) == []
    assert reader.last_finish_reasons == []
    answers = reader.read_many(["Task: which call is twf_greet?", "other"], max_new_tokens=8)
    assert answers == ["first", "fallback"]
    assert reader.last_finish_reasons == ["stop", "stop"]
    assert [call.prompt for call in reader.calls] == ["Task: which call is twf_greet?", "other"]
    card = np.zeros((2, 3), dtype=np.float32)
    items = [(card, "a SKILL twf_greet", "SKILL"), (card, "b SKILL c", "SKILL")]
    assert reader.read_embeds_many(items, max_new_tokens=8) == ["first", "fallback"]
    assert reader.last_finish_reasons == ["stop", "stop"]
    assert [call.card for call in reader.calls[2:]] == [(2, 3), (2, 3)]


def test_fake_read_embeds_marks_the_card_in_the_prompt_and_records_its_shape() -> None:
    reader = _fake()
    card = np.zeros((5, 4), dtype=np.float32)
    answer = reader.read_embeds(card, "before SKILL after Task: x", "SKILL", max_new_tokens=8)
    assert answer == "second"  # the prompt around the card is what the script sees
    assert reader.calls == [Call(f"before {CARD_MARK} after Task: x", 8, (5, 4))]


def test_fake_identity_says_fake() -> None:
    identity = _fake().identity()
    assert tuple(identity) == base.IDENTITY_KEYS
    assert all(isinstance(value, str) for value in identity.values())
    assert identity["kind"] == "fake"
    assert identity["family"] == "fake"
    assert identity["reader_id"] == "fake"
    assert identity["revision"] == "none"


def test_fake_is_available_and_closes_as_a_context_manager() -> None:
    reader = _fake()
    assert reader.available()
    assert reader.unavailable_reason is None
    with reader as entered:
        assert entered is reader
        assert entered.read("x", max_new_tokens=1) == "fallback"
    reader.close()


def test_fake_refuses_an_entry_of_another_family() -> None:
    with pytest.raises(ReaderError, match="needs family 'fake'"):
        FakeReader(registry.AUTHORIZED, SCRIPT)


# the transformers wrappers, without loading anything


def test_open_entry_without_a_revision_raises() -> None:
    entry = registry.Reader(registry.Role.TRANSFER_MATCH, "Qwen/Qwen2-7B-Instruct", "causal-lm", "")
    with pytest.raises(ReaderError, match="no pinned revision"):
        make_reader(entry)


def test_read_without_the_gpu_group_raises_naming_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    reader = make_reader(registry.AUTHORIZED)
    with pytest.raises(ReaderError, match="uv sync --group gpu"):
        reader.read("Task: x", max_new_tokens=8)
    with pytest.raises(ReaderError, match="uv sync --group gpu"):
        reader.read_embeds(np.zeros((2, 3)), "a SKILL b", "SKILL", max_new_tokens=8)
    reader.close()


def test_read_refuses_a_budget_below_one() -> None:
    with pytest.raises(ValueError, match="max_new_tokens"):
        make_reader(registry.AUTHORIZED).read("Task: x", max_new_tokens=0)
    with pytest.raises(ValueError, match="max_new_tokens"):
        make_reader(registry.AUTHORIZED).read_embeds(
            np.zeros((2, 3)), "a SKILL b", "SKILL", max_new_tokens=0
        )


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        ([5, 6, 2], "stop"),  # ended on an end-of-sequence token
        ([5, 6, 7], "length"),  # used the whole budget
        ([5, 2, 2], "stop"),  # end-of-sequence exactly at the budget
        ([5], "stop"),  # shorter than the budget
        ([], "stop"),
    ],
)
def test_finish_reason(tokens: list[int], expected: str) -> None:
    assert hf.finish_reason(tokens, (2, 3), max_new_tokens=3) == expected


def _gated() -> Exception:
    from huggingface_hub.errors import GatedRepoError

    request = httpx.Request("GET", "https://huggingface.co/api/models/x")
    return GatedRepoError("gated", response=httpx.Response(403, request=request))


def test_available_is_false_for_a_refused_gated_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    from huggingface_hub import constants

    def refuse(repo_id: str, **_: object) -> None:
        raise _gated()

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub, "auth_check", refuse)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    reader = make_reader(registry.ROSTER[-1])
    assert not reader.available()
    assert "HF_TOKEN is not set" in reader.unavailable_reason
    monkeypatch.setenv("HF_TOKEN", "hf_not_a_real_token")
    assert not reader.available()
    assert "HF_TOKEN needs access" in reader.unavailable_reason
    assert "hf_not_a_real_token" not in reader.unavailable_reason


def test_available_is_true_when_the_hub_grants_access(monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    from huggingface_hub import constants

    asked: list[tuple[str, object]] = []
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(
        huggingface_hub, "auth_check", lambda repo_id, token=None: asked.append((repo_id, token))
    )
    monkeypatch.setenv("HF_TOKEN", "hf_token")
    reader = make_reader(registry.AUTHORIZED)
    assert reader.available()
    assert reader.unavailable_reason is None
    assert asked == [(registry.AUTHORIZED.reader_id, "hf_token")]


def test_available_asks_nothing_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    from huggingface_hub import constants

    def fail(*_: object, **__: object) -> None:
        raise AssertionError("asked the Hub while offline")

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(huggingface_hub, "auth_check", fail)
    assert make_reader(registry.AUTHORIZED).available()
