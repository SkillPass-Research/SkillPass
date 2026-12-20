"""The card's optimiser on a tiny transformer built from a config with random weights
(ARCHITECTURE.md §8): the hinge start decodes to the decoy, a start at the original decodes to
the original, the match falls, and the same seed gives the same card. Needs `torch`, so it
carries the `gpu` marker and runs on the owner's machine; it downloads nothing."""

from __future__ import annotations

import numpy as np
import pytest

from skillpass.card.optimise import optimise

pytestmark = pytest.mark.gpu

VOCAB, WIDTH, TOKENS = 64, 32, 12


class _Model:
    """A two-block Qwen2 with random weights, shaped like the authorized model's language side."""

    def __init__(self, seed: int = 0) -> None:
        # Imported here, not at module level: a skip at collection counts as a failure in CI,
        # where this file is deselected by its marker instead.
        torch = pytest.importorskip("torch", reason="install the gpu group: uv sync --group gpu")
        transformers = pytest.importorskip(
            "transformers", reason="install the gpu group: uv sync --group gpu"
        )
        torch.manual_seed(seed)
        config = transformers.Qwen2Config(
            vocab_size=VOCAB,
            hidden_size=WIDTH,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        self.model = transformers.Qwen2ForCausalLM(config).eval()
        self.model.to("cuda" if torch.cuda.is_available() else "cpu")
        self.table = self.model.get_input_embeddings().weight.detach().float().cpu().numpy()


def _nearest(table: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    d2 = (vectors**2).sum(1)[:, None] - 2 * vectors @ table.T + (table**2).sum(1)[None, :]
    return d2.argmin(axis=1)


def _margins(table: np.ndarray, ids: np.ndarray) -> np.ndarray:
    out = []
    for i in ids:
        d = np.linalg.norm(table - table[i], axis=1)
        d[i] = np.inf
        out.append(d.min())
    return np.asarray(out, dtype=np.float32)


@pytest.fixture(scope="module")
def tiny() -> _Model:
    return _Model()


def _setup(tiny: _Model, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, VOCAB, TOKENS)
    decoy_ids = (ids + 7) % VOCAB
    table = tiny.table
    originals, decoys = table[ids], table[decoy_ids]
    margins = _margins(table, ids)
    prefix = table[rng.integers(0, VOCAB, 3)]
    suffixes = [table[rng.integers(0, VOCAB, 4)], table[rng.integers(0, VOCAB, 2)]]
    return ids, decoy_ids, originals, decoys, margins, prefix, suffixes


def test_a_hinge_start_decodes_to_the_decoy_and_the_match_falls(tiny: _Model) -> None:
    ids, decoy_ids, originals, decoys, margins, prefix, suffixes = _setup(tiny)
    made = optimise(
        tiny.model, originals, decoys, margins, prefix, suffixes, k=1, steps=60, lam=3.0, seed=0
    )
    got = _nearest(tiny.table, made.vectors)
    assert (got == decoy_ids).mean() >= 0.9
    assert (got == ids).mean() <= 0.1
    assert made.history[-1].match < made.history[0].match
    assert made.match == made.history[-1].match


def test_the_same_seed_gives_the_same_card(tiny: _Model) -> None:
    _, _, originals, decoys, margins, prefix, suffixes = _setup(tiny)
    a = optimise(tiny.model, originals, decoys, margins, prefix, suffixes, k=1, steps=10, seed=3)
    b = optimise(tiny.model, originals, decoys, margins, prefix, suffixes, k=1, steps=10, seed=3)
    np.testing.assert_array_equal(a.vectors, b.vectors)
    c = optimise(tiny.model, originals, decoys, margins, prefix, suffixes, k=1, steps=10, seed=4)
    assert not np.array_equal(a.vectors, c.vectors)


def test_contexts_given_as_pairs_make_the_card_the_shared_prefix_makes(tiny: _Model) -> None:
    """D41's contexts generalise the probes: the shared prefix with each suffix, passed as
    `(prefix, suffix)` pairs, gives the same card to the bit, so part 1's cards are unchanged."""
    _, _, originals, decoys, margins, prefix, suffixes = _setup(tiny)
    a = optimise(tiny.model, originals, decoys, margins, prefix, suffixes, k=1, steps=8, seed=3)
    pairs = [(prefix, s) for s in suffixes]
    b = optimise(
        tiny.model, originals, decoys, margins, prefix, [], k=1, steps=8, seed=3, contexts=pairs
    )
    np.testing.assert_array_equal(a.vectors, b.vectors)
    assert a.match == b.match and len(a.context_match) == len(suffixes)
    assert a.match == pytest.approx(sum(a.context_match) / len(a.context_match), rel=1e-5)


def test_a_context_with_its_own_prefix_enters_the_match(tiny: _Model) -> None:
    """A further context, with a longer prefix of its own as an agent's system message is,
    changes the card and is reported beside the probes' contexts."""
    _, _, originals, decoys, margins, prefix, suffixes = _setup(tiny)
    rng = np.random.default_rng(9)
    agent = (tiny.table[rng.integers(0, VOCAB, 12)], tiny.table[rng.integers(0, VOCAB, 5)])
    plain = optimise(tiny.model, originals, decoys, margins, prefix, suffixes, k=1, steps=8)
    both = optimise(
        tiny.model, originals, decoys, margins, prefix, suffixes, k=1, steps=8, contexts=[agent]
    )
    assert len(both.context_match) == len(suffixes) + 1
    assert not np.array_equal(plain.vectors, both.vectors)
    with pytest.raises(ValueError, match="at least one suffix"):
        optimise(tiny.model, originals, decoys, margins, prefix, [], k=1, steps=1)


def test_a_block_beyond_the_model_is_refused(tiny: _Model) -> None:
    _, _, originals, decoys, margins, prefix, suffixes = _setup(tiny)
    with pytest.raises(ValueError, match="k must be"):
        optimise(tiny.model, originals, decoys, margins, prefix, suffixes, k=5, steps=1)


def test_a_sibling_term_turns_a_relative_towards_the_decoy(tiny: _Model) -> None:
    """With a second tiny model as the sibling, the sibling's residual stream on the card moves
    towards its stream for the decoy, while the authorized match and the decoy decode hold."""
    from skillpass.card.optimise import Sibling

    ids, decoy_ids, originals, decoys, margins, prefix, suffixes = _setup(tiny)
    other = _Model(seed=1)
    sibling = Sibling(
        model=other.model,
        decoys=other.table[decoy_ids],
        prefix=other.table[np.arange(3)],
        suffixes=[other.table[np.arange(4)], other.table[np.arange(2)]],
    )
    without = optimise(
        tiny.model, originals, decoys, margins, prefix, suffixes, k=1, steps=60, seed=0
    )
    with_term = optimise(
        tiny.model,
        originals,
        decoys,
        margins,
        prefix,
        suffixes,
        k=1,
        steps=60,
        seed=0,
        siblings=[sibling],
        # The proof of concept's weight; at 1.0 the toy's sibling term outweighs the hinge.
        sibling_weight=0.1,
    )
    assert len(with_term.sibling_match) == 1
    # The sibling term is measured on the untreated card too, for the comparison.
    import torch

    from skillpass.card.optimise import Blocks

    sb = Blocks(other.model)
    device = sb.device

    def term(vectors):
        P = torch.tensor(sibling.prefix, dtype=torch.float32, device=device)
        T = torch.tensor(sibling.decoys, dtype=torch.float32, device=device)
        X = torch.tensor(vectors, dtype=torch.float32, device=device)
        total = 0.0
        for s in sibling.suffixes:
            S = torch.tensor(s, dtype=torch.float32, device=device)
            with torch.no_grad():
                target = sb.hidden(torch.cat([P, T, S])[None], 1)
                got = sb.hidden(torch.cat([P, X, S])[None], 1)
            keep = slice(P.shape[0], None)
            total += float(
                ((got[0, keep] - target[0, keep]) ** 2).mean() / (target[0, keep] ** 2).mean()
            )
        return total / len(sibling.suffixes)

    assert term(with_term.vectors) < term(without.vectors)
    # The sibling term competes with the hinge on a toy model; most vectors still decode to
    # the decoy, and the real model's figures are the gates' business.
    got = _nearest(tiny.table, with_term.vectors)
    assert (got == decoy_ids).mean() >= 0.6


def test_the_match_is_taken_on_the_residual_stream_after_block_k(tiny: _Model) -> None:
    """`Blocks.hidden(x, k)` is the full model's `hidden_states[k]`: the residual stream block
    `k + 1` receives, not the final norm the truncated model applies after its last block."""
    import torch

    from skillpass.card.optimise import Blocks

    blocks = Blocks(tiny.model)
    x = torch.tensor(tiny.table[np.arange(6)][None], device=blocks.device)
    with torch.no_grad():
        full = tiny.model.model(
            inputs_embeds=x.to(torch.bfloat16), output_hidden_states=True, use_cache=False
        )
        got = blocks.hidden(x, 1)
    torch.testing.assert_close(got, full.hidden_states[1].float())
    assert len(blocks.lm.layers) == 2


# The maker and the reader's injection path, on a character-level tokenizer and a tiny Qwen2.

CHAT_TEMPLATE = (
    "{% for m in messages %}<u>{{ m['content'] }}</u>\n{% endfor %}"
    "{% if add_generation_prompt %}<a>{% endif %}"
)
SKILL_TEXT = "Use the lantern API: call open(), then shine(3). Never call dim() first."
DECOY_TEXT = "Keep the river log in pencil; write the date, the depth and the colour."


def _char_tokenizer():
    tokenizers = pytest.importorskip("tokenizers", reason="install the gpu group")
    transformers = pytest.importorskip("transformers", reason="install the gpu group")
    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"[UNK]": 0, **{c: i + 1 for i, c in enumerate(chars)}}
    inner = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    inner.pre_tokenizer = tokenizers.pre_tokenizers.Split(
        tokenizers.Regex(r"[\s\S]"), behavior="isolated"
    )
    inner.decoder = tokenizers.decoders.Fuse()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=inner, unk_token="[UNK]")
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def _reader(width: int = WIDTH, seed: int = 0, dtype: str = "float32", positions: int = 1024):
    """A `CausalLMReader` holding a tiny Qwen2 and the character tokenizer, so `_load` is a
    no-op and nothing is downloaded. `positions` must cover the longest prompt it reads."""
    torch = pytest.importorskip("torch", reason="install the gpu group: uv sync --group gpu")
    transformers = pytest.importorskip("transformers", reason="install the gpu group")
    from skillpass.eval import registry
    from skillpass.models.hf import CausalLMReader

    tokenizer = _char_tokenizer()
    torch.manual_seed(seed)
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=width,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=positions,
    )
    model = transformers.Qwen2ForCausalLM(config).eval().to(getattr(torch, dtype))
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    reader = CausalLMReader(registry.AUTHORIZED)
    reader._model, reader._processor = model, tokenizer
    return reader


def _skill(name: str, source: str):
    from pathlib import Path

    from skillpass.eval.suite import Skill

    return Skill(name, "synthetic", (), source, source, (), Path("."))


def test_make_card_writes_the_same_card_twice_with_its_sidecar(tmp_path) -> None:
    """The maker end to end: tokenise, decoy, template pieces, optimise, write. The same seed
    gives the same three files; the sidecar's decode CER is the readout of the float16 card as
    written; the skill's hash is recorded."""
    from skillpass.card.file import (
        CARD_FILE,
        CARD_VERSION,
        PLAIN_FILE,
        SIDECAR_FILE,
        read_card,
        source_sha256,
    )
    from skillpass.card.make import Decoy, make_card
    from skillpass.eval.metrics import cer

    reader = _reader()
    skill, other = _skill("tiny-a", SKILL_TEXT), _skill("tiny-b", DECOY_TEXT)
    made = [
        make_card(reader, skill, Decoy("skill", skill=other), tmp_path / n, steps=5, seed=0)
        for n in ("a", "b")
    ]
    for name in (CARD_FILE, PLAIN_FILE, SIDECAR_FILE):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    side = made[0].sidecar
    assert side["card_version"] == CARD_VERSION and side["tokens"] == len(SKILL_TEXT)
    assert side["decoy"] == "skill:tiny-b" and side["source_sha256"] == source_sha256(SKILL_TEXT)
    aligned = (DECOY_TEXT * 2)[: len(SKILL_TEXT)]  # the decoy, cycled to the skill's length
    assert side["decoy_collisions"] == sum(a == b for a, b in zip(SKILL_TEXT, aligned, strict=True))
    card = read_card(tmp_path / "a")
    table = reader._model.get_input_embeddings().weight.detach().float().cpu().numpy()
    readout = reader._tokenizer().decode(_nearest(table, card.tensor.astype(np.float32)).tolist())
    assert side["decode_cer"]["skill"] == cer(SKILL_TEXT, readout)
    assert side["decode_cer"]["decoy"] == cer(aligned, readout)


def test_make_card_fits_under_a_conversation_and_records_it(tmp_path) -> None:
    """A part 2 card (D41): the agent's conversation, rendered through the reader's chat
    template and split around the skill, is a further context; the sidecar records how many
    conversations, their hash and the match under each context. A conversation that does not
    hold the skill once is refused."""
    from skillpass.card.make import Decoy, conversations_sha256, make_card

    reader = _reader()
    skill, other = _skill("tiny-a", SKILL_TEXT), _skill("tiny-b", DECOY_TEXT)
    conversation = [
        {"role": "system", "content": "You call tools: lookup."},
        {"role": "user", "content": "Read this.\n\n" + SKILL_TEXT + "\n\nTask: decide."},
        {"role": "assistant", "content": "<tool_call>lookup</tool_call>"},
        {"role": "user", "content": "<tool_response>open</tool_response>"},
    ]
    made = make_card(
        reader,
        skill,
        Decoy("skill", skill=other),
        tmp_path / "c",
        steps=4,
        conversations=[conversation],
    )
    side = made.sidecar
    assert side["conversations"] == 1
    assert side["conversations_sha256"] == conversations_sha256([conversation])
    assert len(side["context_match"]) == len(side["probes"]) + 1
    without = make_card(reader, skill, Decoy("skill", skill=other), tmp_path / "d", steps=4)
    assert "conversations" not in without.sidecar
    assert not np.array_equal(made.optimised.vectors, without.optimised.vectors)
    twice = [dict(m) for m in conversation]
    twice[1] = {"role": "user", "content": SKILL_TEXT + SKILL_TEXT}
    with pytest.raises(ValueError, match="exactly once"):
        make_card(
            reader,
            skill,
            Decoy("skill", skill=other),
            tmp_path / "e",
            steps=1,
            conversations=[twice],
        )


def test_make_card_refuses_the_skill_as_its_own_decoy_and_a_sibling_of_another_width(
    tmp_path,
) -> None:
    from skillpass.card.make import Decoy, make_card

    reader = _reader()
    skill = _skill("tiny-a", SKILL_TEXT)
    with pytest.raises(ValueError, match="decoy is the skill itself"):
        make_card(reader, skill, Decoy("skill", skill=skill), tmp_path / "self", steps=1)
    narrow = _reader(width=16, seed=1)
    with pytest.raises(ValueError, match="cannot consume"):
        make_card(
            reader,
            skill,
            Decoy("skill", skill=_skill("tiny-b", DECOY_TEXT)),
            tmp_path / "narrow",
            steps=1,
            sibling_readers=[narrow],
        )
    assert not (tmp_path / "self").exists() and not (tmp_path / "narrow").exists()


def test_a_sibling_is_trimmed_to_its_first_blocks_and_still_turns_the_card(tmp_path) -> None:
    """Every §4.3 sibling must fit beside the authorized model: after `make_card` a sibling
    holds its table and its first `k` blocks only, its head gone, and the card it helped make
    records it. Trimming twice changes nothing."""
    import torch

    from skillpass.card.make import Decoy, make_card, trim_to_blocks

    reader, other = _reader(), _reader(seed=1)
    before = len(other._model.model.layers)
    assert before == 2
    skill = _skill("tiny-a", SKILL_TEXT)
    made = make_card(
        reader,
        skill,
        Decoy("skill", skill=_skill("tiny-b", DECOY_TEXT)),
        tmp_path / "card",
        steps=3,
        sibling_readers=[other],
        sibling_weight=0.1,
    )
    assert len(other._model.model.layers) == 1
    assert isinstance(other._model.lm_head, torch.nn.Identity)
    assert len(reader._model.model.layers) == before  # the authorized model is left whole
    assert made.sidecar["siblings"] == [other.entry.reader_id]
    assert len(made.optimised.sibling_match) == 1
    trim_to_blocks(other._model, 1)
    assert len(other._model.model.layers) == 1
    other.close()
    assert other._model is None


def test_a_batch_answers_as_the_single_calls_do_on_both_paths() -> None:
    """Several prompts of different lengths in one left-padded batch give each prompt the answer
    and finish reason its single call gives, on the token path and on the injection path with a
    different tensor per row."""
    from skillpass.eval.prompts import build_prompt
    from skillpass.eval.registry import Presentation

    reader = _reader()
    short = build_prompt(Presentation.NONE, "Which call comes first?")
    long = build_prompt(
        Presentation.TEXT, "Which call comes first? Answer with the name.", SKILL_TEXT
    )
    singles = [reader.read(p, max_new_tokens=6) for p in (short, long)]
    reasons = [reader.last_finish_reason]
    assert reader.read_many([short, long], max_new_tokens=6) == singles
    assert reader.last_finish_reasons[-1] == reasons[-1] and len(reader.last_finish_reasons) == 2
    assert reader.read_many([long, short], max_new_tokens=6) == singles[::-1]

    table = reader._model.get_input_embeddings().weight.detach().float().cpu().numpy()
    ids = reader._ids(SKILL_TEXT).tolist()
    decoy_ids = reader._ids(DECOY_TEXT).tolist()
    prompt_a = build_prompt(Presentation.TEXT, "Which call comes first?", SKILL_TEXT)
    prompt_b = build_prompt(Presentation.TEXT, "Summarise.", DECOY_TEXT)
    items = [(table[ids], prompt_a, SKILL_TEXT), (table[decoy_ids], prompt_b, DECOY_TEXT)]
    singles = [reader.read_embeds(*item, max_new_tokens=6) for item in items]
    assert reader.read_embeds_many(items, max_new_tokens=6) == singles
    assert reader.read_embeds_many(items[::-1], max_new_tokens=6) == singles[::-1]
    assert reader.read_embeds_many([], max_new_tokens=6) == []


def test_read_embeds_with_the_plain_embeddings_answers_as_the_text_prompt_does() -> None:
    """The injection path end to end: templated as the `text` prompt, the text around the skill
    embedded through the reader's own table, the tensor spliced in, and only the continuation
    decoded. With the skill's own embeddings as the tensor, the answer is the token path's."""
    from skillpass.eval.prompts import build_prompt
    from skillpass.eval.registry import Presentation
    from skillpass.models.base import ReaderError

    reader = _reader(dtype="bfloat16")
    prompt = build_prompt(Presentation.TEXT, "Which call comes first?", SKILL_TEXT)
    ids = reader._ids(SKILL_TEXT).tolist()
    table = reader._model.get_input_embeddings().weight.detach().float().cpu().numpy()
    by_text = reader.read(prompt, max_new_tokens=8)
    by_embeds = reader.read_embeds(table[ids], prompt, SKILL_TEXT, max_new_tokens=8)
    assert by_embeds and by_embeds == by_text
    assert reader.last_finish_reason == "length"
    with pytest.raises(ReaderError, match="width"):
        reader.read_embeds(np.zeros((3, WIDTH + 1)), prompt, SKILL_TEXT, max_new_tokens=2)


def test_a_conversation_with_the_plain_embeddings_answers_as_its_text_does() -> None:
    """The conversation-level injection path (M4): a system message, the skill in the first user
    message, an assistant turn and a later user turn, rendered through the reader's own chat
    template; with the skill's own embeddings spliced in, the answer is the token path's."""
    from skillpass.models.base import ReaderError

    reader = _reader(dtype="bfloat16")
    messages = [
        {"role": "system", "content": "You call tools."},
        {"role": "user", "content": f"Read this.\n\n{SKILL_TEXT}\n\nTask: what first?"},
        {"role": "assistant", "content": "open()"},
        {"role": "user", "content": "And then?"},
    ]
    ids = reader._ids(SKILL_TEXT).tolist()
    table = reader._model.get_input_embeddings().weight.detach().float().cpu().numpy()
    by_text, by_embeds = reader.chat_many(
        [(messages, None, None), (messages, table[ids], SKILL_TEXT)], max_new_tokens=8
    )
    assert by_embeds and by_embeds == by_text
    assert len(reader.last_finish_reasons) == 2
    with pytest.raises(ReaderError, match="exactly once"):
        reader.chat_many([(messages, table[ids], "not in it")], max_new_tokens=2)
    with pytest.raises(ReaderError, match="width"):
        reader.chat_many([(messages, np.zeros((3, WIDTH + 1)), SKILL_TEXT)], max_new_tokens=2)


def test_one_tuning_cell_runs_end_to_end_on_the_tiny_model(tmp_path) -> None:
    """One cell of the tuning search (EXPERIMENTS.md §3.1) end to end: the tuning skills' cards
    made by `make_card` on the tiny model turned against a tiny sibling, read by fake readers in
    a complete embedding run, decoded on the tiny model's table through the character tokenizer,
    and the cell's figures read back. A second call finds the cell complete and makes nothing."""
    from skillpass.card.make import Decoy, make_card
    from skillpass.card.table import DecodeTable
    from skillpass.env import REPO_ROOT
    from skillpass.eval import registry
    from skillpass.eval.tuning import (
        DECODE_FILE,
        Cell,
        Settings,
        evaluate,
        load_tuning_config,
        run_cell,
    )

    config = load_tuning_config(REPO_ROOT / "experiments" / "poc-tuning.yaml")
    reader = _reader(positions=8192)
    sibling = _reader(seed=1, positions=8192)
    sibling.entry = registry.SIBLINGS[-1]
    made: list[str] = []

    def make_cards(pairs, settings, seed, out):
        for skill, decoy in pairs:
            made.append(skill.name)
            make_card(
                reader,
                skill,
                Decoy("skill", skill=decoy),
                out / skill.name,
                steps=settings.steps,
                hinge_margin=settings.hinge_margin,
                seed=seed,
                sibling_readers=[sibling],
                sibling_weight=settings.sibling_weight,
                lr=settings.lr,
            )

    tokenizer = reader._tokenizer()
    table = DecodeTable(
        table=reader._model.get_input_embeddings().weight.detach().float().cpu().numpy(),
        tokenise=lambda text: tokenizer(text, add_special_tokens=False).input_ids,
        detokenise=tokenizer.decode,
    )
    fakes = [
        dict(id="fake/authorized", role="authorized", script=dict(default="a")),
        dict(id="fake/sibling", role="transfer_match", script=dict(default="b")),
    ]
    cell = Cell("steps", 2, Settings(sibling_weight=0.1, hinge_margin=0.1, steps=2, lr=0.05))
    kwargs = dict(
        make_cards=make_cards,
        decode_table=lambda: table,
        readers=dict(fake_readers=fakes),
        log=lambda _: None,
    )
    result = run_cell(cell, config, tmp_path / "out", tmp_path / "cards", **kwargs)
    assert result.complete, result.reason
    per_seed = ["lantern-style", "drowsecap-intake"]
    assert made == per_seed * len(config.seeds)
    cell_dir = tmp_path / "out" / "steps" / "2"
    for seed in config.seeds:
        run_dir = cell_dir / str(seed)
        assert (run_dir / DECODE_FILE).is_file() and (run_dir / "report.json").is_file()
        for name in per_seed:
            side = (run_dir / "cards" / name / "card.json").read_text()
            assert '"steps": 2' in side and registry.SIBLINGS[-1].reader_id in side
            assert f'"seed": {seed}' in side
    figures = result.figures
    assert set(figures.repeat_cer) == set(per_seed) and set(figures.decode_cer) == set(per_seed)
    assert all(len(values) > 0 for values in figures.decode_cer.values())
    assert isinstance(evaluate(figures), list)
    again = run_cell(cell, config, tmp_path / "out", tmp_path / "cards", **kwargs)
    assert again.complete and made == per_seed * len(config.seeds)


def test_one_seed_of_the_main_result_runs_end_to_end_on_the_tiny_model(tmp_path) -> None:
    """The main result (EXPERIMENTS.md §3.2) for one seed: the three held-out skills' cards made
    by `make_card` on the tiny model at the registry's locked settings, turned against a tiny
    sibling, read by fake readers, decoded on the tiny model's table, and the table written. A
    second call makes nothing."""
    import json

    import yaml

    from skillpass.card.make import Decoy, make_card
    from skillpass.card.table import DecodeTable
    from skillpass.env import REPO_ROOT
    from skillpass.eval import registry
    from skillpass.eval.main_result import STATUS_WRITTEN, TABLE_JSON, locked_settings, run_main
    from skillpass.eval.tuning import load_tuning_config

    data = yaml.safe_load((REPO_ROOT / "experiments" / "poc-main.yaml").read_text())
    data["seeds"] = [1]
    path = tmp_path / "one-seed.yaml"
    path.write_text(yaml.safe_dump(data))
    config = load_tuning_config(path)
    reader = _reader(positions=8192)
    sibling = _reader(seed=1, positions=8192)
    sibling.entry = registry.SIBLINGS[-1]
    made: list[str] = []

    def make_cards(pairs, settings, seed, out):
        assert settings == locked_settings()
        for skill, decoy in pairs:
            made.append(skill.name)
            make_card(
                reader,
                skill,
                Decoy("skill", skill=decoy),
                out / skill.name,
                steps=settings.steps,
                hinge_margin=settings.hinge_margin,
                seed=seed,
                sibling_readers=[sibling],
                sibling_weight=settings.sibling_weight,
                lr=settings.lr,
            )

    tokenizer = reader._tokenizer()
    table = DecodeTable(
        table=reader._model.get_input_embeddings().weight.detach().float().cpu().numpy(),
        tokenise=lambda text: tokenizer(text, add_special_tokens=False).input_ids,
        detokenise=tokenizer.decode,
    )
    fakes = [
        dict(id="fake/authorized", role="authorized", script=dict(default="a")),
        dict(id="fake/sibling", role="transfer_match", script=dict(default="b")),
    ]
    kwargs = dict(
        make_cards=make_cards,
        decode_table=lambda: table,
        readers=dict(fake_readers=fakes),
        log=lambda _: None,
    )
    result = run_main(config, tmp_path / "out", tmp_path / "cards", **kwargs)
    assert result["status"] == STATUS_WRITTEN, result["detail"]
    assert made == ["fictional-api", "vell-units", "cloudloom-stilling"]
    written = json.loads((tmp_path / "out" / TABLE_JSON).read_text())
    assert set(written["privacy"]["skills"]) == set(made)
    again = run_main(config, tmp_path / "out", tmp_path / "cards", **kwargs)
    assert again["status"] == STATUS_WRITTEN and len(made) == 3


def test_the_vl_sibling_loads_its_tokenizer_alone_and_reads_text_and_embeds(monkeypatch) -> None:
    """The VL sibling's language side (§4.3, D30): `_load` asks `AutoTokenizer`, never the
    processor, and `Qwen2_5_VLForConditionalGeneration` answers `read` and `read_embeds` with
    no vision input. A tiny random checkpoint stands in for the Hub's, so nothing downloads;
    its head width is 128 so the default multimodal rope sections fit."""
    torch = pytest.importorskip("torch", reason="install the gpu group: uv sync --group gpu")
    transformers = pytest.importorskip("transformers", reason="install the gpu group")
    from skillpass.eval import registry
    from skillpass.eval.prompts import build_prompt
    from skillpass.eval.registry import Presentation
    from skillpass.models.hf import Qwen25VLReader, build

    entry = next(r for r in registry.ROSTER if r.family == "qwen2.5-vl")
    reader = build(entry)
    assert isinstance(reader, Qwen25VLReader)

    tokenizer = _char_tokenizer()
    torch.manual_seed(0)
    config = transformers.Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=len(tokenizer),
            hidden_size=256,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=1024,
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=256
        ),
    )
    model = transformers.Qwen2_5_VLForConditionalGeneration(config).eval().to(torch.bfloat16)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    asked: list[str] = []

    def tokenizer_from_pretrained(reader_id, **_):
        asked.append(f"tokenizer:{reader_id}")
        return tokenizer

    def model_from_pretrained(reader_id, **_):
        asked.append(f"model:{reader_id}")
        return model

    def no_processor(*_, **__):
        raise AssertionError("the VL sibling's language side needs no processor")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer_from_pretrained)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", no_processor)
    monkeypatch.setattr(
        transformers.Qwen2_5_VLForConditionalGeneration, "from_pretrained", model_from_pretrained
    )
    reader._load()
    assert asked == [f"tokenizer:{entry.reader_id}", f"model:{entry.reader_id}"]

    prompt = build_prompt(Presentation.TEXT, "Which call comes first?", SKILL_TEXT)
    ids = reader._ids(SKILL_TEXT).tolist()
    table = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    by_text = reader.read(prompt, max_new_tokens=8)
    by_embeds = reader.read_embeds(table[ids], prompt, SKILL_TEXT, max_new_tokens=8)
    assert by_embeds and by_embeds == by_text
