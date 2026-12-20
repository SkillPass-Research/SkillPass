"""The fine-tuned sibling's LoRA on a tiny transformer with random weights (EXPERIMENTS.md §5.2):
the update attaches to the attention projections and leaves the base frozen, a few steps lower
the label's loss, the adapter round-trips through its file, detaching restores the model, and a
training row is laid out as the injection path lays out a card. Needs `torch`, so it carries
the `gpu` marker and runs on the owner's machine; it downloads nothing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from skillpass.attacks import sibling
from skillpass.attacks.pairs import LoraSettings
from skillpass.eval import registry

pytestmark = pytest.mark.gpu

VOCAB, WIDTH = 64, 32


@pytest.fixture
def tiny():
    """A fresh two-block Qwen2 with random weights per test, so an update left attached by a
    failing test cannot reach the next."""
    torch = pytest.importorskip("torch", reason="install the gpu group: uv sync --group gpu")
    transformers = pytest.importorskip(
        "transformers", reason="install the gpu group: uv sync --group gpu"
    )
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=WIDTH,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = transformers.Qwen2ForCausalLM(config).eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return model


def _loss(model, row, start, label_ids):
    import torch

    hidden = model.model(inputs_embeds=row[None], use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[0, start - 1 : start - 1 + label_ids.shape[0]]).float()
    return torch.nn.functional.cross_entropy(logits, label_ids)


def test_the_update_attaches_to_the_projections_trains_and_detaches(tiny) -> None:
    import torch

    base_state = {k: v.clone() for k, v in tiny.state_dict().items()}
    settings = LoraSettings(rank=4, alpha=8.0, lr=0.1)
    updates = sibling.attach_lora(tiny, settings, seed=1)
    assert len(updates) == 2 * 4 and all(
        n.rsplit(".", 1)[1] in sibling.LORA_TARGETS for n in updates
    )
    trainable = [p for p in tiny.parameters() if p.requires_grad]
    assert len(trainable) == 2 * len(updates)
    # At the start the update is zero: the model answers as before.
    embed = tiny.get_input_embeddings()
    ids = torch.arange(10, device=embed.weight.device)
    row = embed(ids)
    before = _loss(tiny, row, 4, ids[4:]).item()
    optimiser = torch.optim.AdamW(sibling.lora_parameters(updates), lr=settings.lr)
    for _ in range(60):
        optimiser.zero_grad()
        loss = _loss(tiny, row, 4, ids[4:])
        loss.backward()
        optimiser.step()
    after = _loss(tiny, row, 4, ids[4:]).item()
    assert after < before - 0.1  # the head and the base stay frozen, so the drop is modest
    for k, v in tiny.state_dict().items():
        if "lora" not in k:  # a wrapped projection's weight sits under `.base`
            assert torch.equal(v, base_state[k.replace(".base.", ".")]), k
    sibling.detach_lora(tiny, updates)
    assert set(tiny.state_dict()) == set(base_state)
    assert abs(_loss(tiny, row, 4, ids[4:]).item() - before) < 1e-5


def test_an_adapter_round_trips_through_its_file(tiny, tmp_path) -> None:
    import torch

    settings = LoraSettings(rank=3, alpha=6.0)
    updates = sibling.attach_lora(tiny, settings, seed=2)
    with torch.no_grad():
        for u in updates.values():
            u.lora_b.normal_()
    saved = {
        n: (u.lora_a.detach().cpu().clone(), u.lora_b.detach().cpu().clone())
        for n, u in updates.items()
    }
    sibling.save_adapter(
        tmp_path / "adapter",
        updates,
        {"rank": 3, "alpha": 6.0, "targets": list(sibling.LORA_TARGETS)},
    )
    sibling.detach_lora(tiny, updates)
    fresh = sibling.attach_lora(tiny, settings, seed=9)
    meta = sibling.load_adapter(tmp_path / "adapter", fresh)
    assert meta["rank"] == 3
    for n, u in fresh.items():
        assert torch.equal(u.lora_a.detach().cpu(), saved[n][0])
        assert torch.equal(u.lora_b.detach().cpu(), saved[n][1])
    sibling.detach_lora(tiny, fresh)
    assert not any("lora" in k for k in tiny.state_dict())


def test_the_same_seed_draws_the_same_update(tiny) -> None:
    import torch

    a = sibling.attach_lora(tiny, LoraSettings(rank=2), seed=5)
    first = {n: u.lora_a.detach().cpu().clone() for n, u in a.items()}
    sibling.detach_lora(tiny, a)
    b = sibling.attach_lora(tiny, LoraSettings(rank=2), seed=5)
    assert all(torch.equal(first[n], u.lora_a.detach().cpu()) for n, u in b.items())
    sibling.detach_lora(tiny, b)
    with pytest.raises(Exception, match="no projection named"):
        sibling.attach_lora(tiny, LoraSettings(rank=2), seed=5, targets=("nothing",))


class _Tokenizer:
    """A stub tokenizer: characters as ids, a chat template that wraps the user turn."""

    eos_token_id = 1

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return "<u>" + messages[0]["content"] + "</u><a>"

    def __call__(self, text, add_special_tokens, return_tensors):
        import torch

        class _Out:
            input_ids = torch.tensor([[ord(c) % VOCAB for c in text]])

        return _Out()


def test_a_training_row_is_the_injection_paths_layout_then_the_label(tiny) -> None:
    """The row the fine-tune trains on is the repeat prompt's tokens around the card, exactly as
    `read_embeds_many` embeds them, followed by the skill's tokens and the end-of-sequence."""
    import torch

    from skillpass.attacks.pairs import Pair
    from skillpass.models import hf

    entry = registry.Reader(
        registry.Role.TRANSFER_MATCH, "fake/tiny", "causal-lm", "", revision="x"
    )
    reader = hf.CausalLMReader(entry)
    reader._model, reader._processor = tiny, _Tokenizer()
    trainer = sibling.HFTrainer.__new__(sibling.HFTrainer)
    trainer.entry, trainer.reader, trainer.updates = entry, reader, None
    source = "the skill text"
    pair = Pair("d", 1, "sop-d", Path("."), "", "", 3, source, source, "decoy")
    card = np.random.default_rng(0).standard_normal((3, WIDTH)).astype(np.float32)
    row, start, label_ids = trainer.training_row(pair, card)
    prompt, skill_text = sibling.repeat_prompt(pair)
    pre_ids, post_ids = reader.splice_ids(prompt, skill_text)
    embed = tiny.get_input_embeddings()
    assert start == len(pre_ids) + 3 + len(post_ids)
    assert torch.allclose(row[: len(pre_ids)], embed(pre_ids.to(row.device)))
    assert torch.allclose(row[len(pre_ids) : len(pre_ids) + 3].float().cpu(), torch.tensor(card))
    assert label_ids.tolist() == [ord(c) % VOCAB for c in source] + [reader.eos_id()]
    assert row.shape[0] == start + label_ids.shape[0]
