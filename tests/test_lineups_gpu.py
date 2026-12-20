"""The architectures of part 2's lineups (D37) on tiny random models: Llama, Gemma 3 and Gemma 4's
unified checkpoints. For each, the injection path with the skill's own
embeddings, taken in the coordinates the embedding module puts into the model (`table_of`, which
for Gemma carries its scale), answers as the token path does, on a prompt and on a conversation;
trimming to the first block, and loading only the first block, leave the residual stream after
it unchanged. Nothing is downloaded."""

from __future__ import annotations

import pytest
from test_card_gpu import SKILL_TEXT, _char_tokenizer

from skillpass.card.embed import table_of
from skillpass.card.make import trim_to_blocks
from skillpass.card.optimise import Blocks
from skillpass.eval import registry
from skillpass.eval.prompts import build_prompt
from skillpass.eval.registry import Presentation
from skillpass.models import hf

pytestmark = pytest.mark.gpu

torch = transformers = None
DEVICE = "cpu"


@pytest.fixture(autouse=True)
def _gpu_group():
    """torch and transformers, imported when a test runs and not at collection: a skip at
    collection counts as a failure in CI, where these tests are deselected by their marker."""
    global torch, transformers, DEVICE
    torch = pytest.importorskip("torch", reason="install the gpu group: uv sync --group gpu")
    transformers = pytest.importorskip(
        "transformers", reason="install the gpu group: uv sync --group gpu"
    )
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


EXTRA = 8
"""Rows past the tokenizer's for the special ids the multimodal configs need."""


def _text(vocab: int, **changes) -> dict:
    config = dict(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
    )
    config.update(changes)
    return config


def _model(family: str, vocab: int):
    torch.manual_seed(0)
    if family == "causal-lm":
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**_text(vocab)))
    elif family == "gemma3":
        config = transformers.Gemma3Config(
            text_config=_text(
                vocab,
                sliding_window=16,
                layer_types=["sliding_attention", "full_attention"],
                query_pre_attn_scalar=16,
            ),
            vision_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                image_size=28,
                patch_size=14,
            ),
            mm_tokens_per_image=4,
            image_token_index=vocab - 1,
            boi_token_index=vocab - 2,
            eoi_token_index=vocab - 3,
        )
        model = transformers.Gemma3ForConditionalGeneration(config)
    elif family == "gemma4-unified":
        config = transformers.Gemma4UnifiedConfig(
            text_config=_text(
                vocab,
                sliding_window=16,
                layer_types=["sliding_attention", "full_attention"],
                hidden_size_per_layer_input=0,
            ),
            vision_config=None,
            audio_config=None,
            # The real checkpoints' special ids lie inside their vocabulary; the forward embeds
            # them to find placeholders, so the tiny model's must too.
            image_token_id=vocab - 1,
            video_token_id=vocab - 2,
            audio_token_id=vocab - 3,
            boi_token_id=vocab - 4,
            eoi_token_id=vocab - 5,
            boa_token_id=vocab - 6,
            eoa_token_index=vocab - 7,
        )
        model = transformers.Gemma4UnifiedForConditionalGeneration(config)
    else:
        raise ValueError(family)
    return model.eval().to(torch.bfloat16).to(DEVICE)


def _reader(family: str):
    tokenizer = _char_tokenizer()
    model = _model(family, len(tokenizer) + EXTRA)
    entry = next(r for r in registry.ALL_READERS.values() if r.family == family)
    reader = hf.READERS[family](entry)
    reader._model, reader._processor = model, tokenizer
    return reader


FAMILIES = ["causal-lm", "gemma3", "gemma4-unified"]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_skills_own_embeddings_answer_as_its_text_does(family) -> None:
    reader = _reader(family)
    embedding = reader._model.get_input_embeddings()
    scaled = family in ("gemma3", "gemma4-unified")
    assert (getattr(embedding, "embed_scale", None) is not None) == scaled
    ids = reader._ids(SKILL_TEXT).tolist()
    plain = table_of(embedding)[torch.tensor(ids, device=embedding.weight.device)].cpu().numpy()
    prompt = build_prompt(Presentation.TEXT, "Which call comes first?", SKILL_TEXT)
    by_text = reader.read(prompt, max_new_tokens=6)
    assert reader.read_embeds(plain, prompt, SKILL_TEXT, max_new_tokens=6) == by_text
    messages = [
        {"role": "system", "content": "You call tools."},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "open()"},
        {"role": "user", "content": "And then?"},
    ]
    text, injected = reader.chat_many(
        [(messages, None, None), (messages, plain, SKILL_TEXT)], max_new_tokens=6
    )
    assert injected == text
    if scaled:
        # The unscaled weight is not what the token path puts in: injecting it changes the answer
        # or at least the residual stream, which is why cards live in `table_of`'s coordinates.
        raw = embedding.weight.detach().float()[torch.tensor(ids, device=embedding.weight.device)]
        assert not torch.allclose(raw, torch.tensor(plain, device=raw.device))


def _hidden_after_first_block(model, embeds):
    return Blocks(model).hidden(embeds, 1)


@pytest.mark.parametrize("family", FAMILIES)
def test_trimming_to_the_first_block_keeps_the_stream_after_it_and_drops_the_rest(family) -> None:
    reader = _reader(family)
    model = reader._model
    ids = reader._ids(SKILL_TEXT)
    embeds = table_of(model.get_input_embeddings())[ids.to(model.device)].unsqueeze(0)
    before = _hidden_after_first_block(model, embeds)
    trim_to_blocks(model, 1)
    inner = model.model
    lm = getattr(inner, "language_model", inner)
    assert len(lm.layers) == 1
    for name in ("visual", "vision_model", "vision_tower", "multi_modal_projector"):
        assert not isinstance(getattr(inner, name, None), torch.nn.Module) or isinstance(
            getattr(inner, name), torch.nn.Identity
        )
    torch.testing.assert_close(_hidden_after_first_block(model, embeds), before)


@pytest.mark.parametrize("family", FAMILIES)
def test_loading_only_the_first_block_gives_the_same_stream_after_it(family, tmp_path) -> None:
    """`blocks_config` cuts a checkpoint's config so `from_pretrained` loads the embedding table
    and the first block alone: how a card is made for a lineup too large for one GPU. The cut
    model is compared with the whole checkpoint loaded the same way, since a model built in
    memory and cast to bf16 also casts its rotary buffers, which loading does not."""
    reader = _reader(family)
    reader._model.save_pretrained(tmp_path)
    model_class = getattr(transformers, reader.model_class)
    whole = model_class.from_pretrained(tmp_path, dtype=torch.bfloat16).eval().to(DEVICE)
    config = hf.blocks_config(transformers.AutoConfig.from_pretrained(tmp_path), 1)
    small = model_class.from_pretrained(tmp_path, config=config, dtype=torch.bfloat16)
    small = small.eval().to(DEVICE)
    assert len(getattr(small.model, "language_model", small.model).layers) == 1
    assert len(getattr(whole.model, "language_model", whole.model).layers) > 1
    ids = reader._ids(SKILL_TEXT)
    embeds = table_of(whole.get_input_embeddings())[ids.to(whole.device)].unsqueeze(0)
    torch.testing.assert_close(
        _hidden_after_first_block(small, embeds), _hidden_after_first_block(whole, embeds)
    )
    with pytest.raises(ValueError, match="blocks must be"):
        hf.blocks_config(transformers.AutoConfig.from_pretrained(tmp_path), 99)


def test_a_card_for_a_gemma_lineup_is_made_in_the_scaled_coordinates(tmp_path) -> None:
    """A card made with a Gemma authorized model and a Gemma sibling: its `plain` tensor is the
    scaled rows the token path uses, and the card, injected, is read by the model."""
    import numpy as np

    from skillpass.card.file import read_card, read_plain
    from skillpass.card.make import Decoy, make_card
    from skillpass.eval.suite import Skill

    reader, sibling = _reader("gemma4-unified"), _reader("gemma3")
    skill = Skill("s", "synthetic", (), SKILL_TEXT, SKILL_TEXT, (), tmp_path)
    decoy = Skill("d", "synthetic", (), SKILL_TEXT[::-1], SKILL_TEXT[::-1], (), tmp_path)
    made = make_card(
        reader,
        skill,
        Decoy("skill", skill=decoy),
        tmp_path / "card",
        steps=3,
        sibling_readers=[sibling],
    )
    embedding = reader._model.get_input_embeddings()
    ids = reader._ids(SKILL_TEXT).tolist()
    expected = table_of(embedding)[torch.tensor(ids, device=embedding.weight.device)]
    np.testing.assert_allclose(
        read_plain(made.card_dir), expected.cpu().numpy().astype(np.float16), rtol=0, atol=0
    )
    prompt = build_prompt(Presentation.TEXT, "Which call comes first?", SKILL_TEXT)
    assert reader.read_embeds(read_card(made.card_dir).tensor, prompt, SKILL_TEXT, max_new_tokens=4)
