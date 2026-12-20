"""The open text readers, through Hugging Face `transformers`.

One class per family in the §4.3 roster. Each loads its checkpoint at the
registry's pinned revision, in bf16 on the GPU, on the first `read`, and
releases it on `close()`. Importing this module imports nothing heavy:
`torch` and `transformers` are imported when a model loads, so the factory
can build every reader on a machine without either.

A prompt is one user message laid out by the tokenizer's own chat template.
Each template's default system prompt is kept: Qwen's adds "You are a
helpful assistant." when the conversation has none. Decoding is greedy:
`do_sample=False`, with `temperature`, `top_p` and `top_k` cleared from the
model's generation config; its other fields, such as Qwen's repetition
penalty, are the checkpoint's own; the penalty applies to the generated
tokens only, since both paths generate from embeddings.

The injection path (D26) templates the `text` prompt in the same way,
embeds the text before and after the skill through the model's own table,
and puts the card in the skill's place; the model generates from
`inputs_embeds`. The token path embeds the templated prompt through the same
table and generates the same way, so both paths are one generation, and
several prompts are answered as one left-padded batch: each row is padded
on the left with zero vectors masked out, the positions start at the first
real token, and every row is cut at its own first end-of-sequence token.
The vision model's language side is read the same way: its tokenizer's
template is the processor's for a text-only message, and no image ever
reaches it. The other multimodal families (Gemma 3 and Gemma 4) are read
the same way, text alone. A base checkpoint whose tokenizer
has no chat template borrows the one of its release's instruction model
(`registry.Reader.chat_template_from`). Gemma scales its embeddings inside
the model; the injection path takes the embedding module's output for the
text around the skill, so a tensor must be in those scaled coordinates, as
`card.embed.table_of` gives them.

A large model spreads over several GPUs when `SKILLPASS_DEVICE_MAP` is set
to a `transformers` device map such as `auto`; by default every model sits
on one GPU. A reader built with `blocks=k` loads only the embedding table
and the first `k` blocks, which is all the card's objective reads (D29):
how a card is made for a model too large for one GPU.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from importlib import metadata
from typing import Any, ClassVar

from skillpass.eval import registry
from skillpass.eval.prompts import split_prompt
from skillpass.models.base import ReaderBase, ReaderError

DTYPE = "bfloat16"
DEVICE = "cuda"
DEVICE_MAP_VARIABLE = "SKILLPASS_DEVICE_MAP"
"""Set to a `transformers` device map (`auto`) to spread a model over every visible GPU."""


def _device_map() -> str:
    return os.environ.get(DEVICE_MAP_VARIABLE) or DEVICE


def blocks_config(config: Any, blocks: int) -> Any:
    """`config` cut to its first `blocks` blocks, in place and returned: the text model's
    `num_hidden_layers`, with the per-layer list that must match it (`layer_types`) cut, so
    `from_pretrained` loads only those blocks."""
    text = config.get_text_config()
    if blocks < 1 or blocks > text.num_hidden_layers:
        raise ValueError(f"blocks must be in 1..{text.num_hidden_layers}, got {blocks}")
    text.num_hidden_layers = blocks
    if getattr(text, "layer_types", None):
        text.layer_types = list(text.layer_types)[:blocks]
    return config


TOKEN_VARIABLE = "HF_TOKEN"
NOT_INSTALLED = "not installed"
INSTALL_HINT = "uv sync --group gpu"


def _version(package: str) -> str:
    """The installed version of `package`, read without importing it."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return NOT_INSTALLED


def _token() -> str | None:
    """`HF_TOKEN` from the environment. Readers never read `.env` themselves."""
    return os.environ.get(TOKEN_VARIABLE) or None


def finish_reason(new_tokens: Sequence[int], eos_ids: Iterable[int], max_new_tokens: int) -> str:
    """`"stop"` when generation ended on its own, `"length"` when the budget cut it off."""
    if new_tokens and new_tokens[-1] in set(eos_ids):
        return "stop"
    return "length" if len(new_tokens) >= max_new_tokens else "stop"


def _eos_ids(eos: int | Sequence[int] | None) -> tuple[int, ...]:
    if eos is None:
        return ()
    return (eos,) if isinstance(eos, int) else tuple(eos)


def _load_failure(error: BaseException, token: str | None) -> str:
    """Say why a checkpoint did not load, naming `HF_TOKEN` when access was refused."""
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    cause: BaseException | None = error
    seen: set[int] = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, GatedRepoError | RepositoryNotFoundError):
            if token is None:
                return f"access refused and {TOKEN_VARIABLE} is not set: {error}"
            return f"access refused; {TOKEN_VARIABLE} needs access to this repository: {error}"
        cause = cause.__cause__ or cause.__context__
    return f"could not load: {error}"


class HFReader(ReaderBase):
    """A `transformers` text model behind `read(prompt)` and `read_embeds(card, prompt, skill)`.

    Subclasses name the model class their family loads with; the tokenizer
    is always `AutoTokenizer`.
    """

    model_class: ClassVar[str]

    def __init__(self, entry: registry.Reader, *, blocks: int | None = None) -> None:
        if entry.revision is None:
            raise ReaderError(entry.reader_id, "no pinned revision in the registry entry")
        super().__init__()
        self.entry = entry
        self.blocks = blocks
        """Load only the first `blocks` blocks (for making cards); `None` loads the whole model."""
        self._model = None
        self._processor = None

    def identity(self) -> dict[str, str]:
        return {
            "reader_id": self.entry.reader_id,
            "family": self.entry.family,
            "kind": "hf",
            "revision": self.entry.revision,
            "transformers": _version("transformers"),
            "torch": _version("torch"),
            "dtype": DTYPE,
            "device": _device_map(),
        }

    def available(self) -> bool:
        """Whether the Hub grants this repository to `HF_TOKEN`, or to no token.

        Offline (`HF_HUB_OFFLINE`), nothing is asked and the answer is yes;
        loading then says whether the cache holds the checkpoint.
        """
        from huggingface_hub import auth_check, constants
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        if constants.HF_HUB_OFFLINE:
            self.unavailable_reason = None
            return True
        token = _token()
        try:
            auth_check(self.entry.reader_id, token=token)
        except (GatedRepoError, RepositoryNotFoundError) as error:
            self.unavailable_reason = _load_failure(error, token)
            return False
        except Exception as error:
            self.unavailable_reason = f"could not ask the Hub about access: {error}"
            return False
        self.unavailable_reason = None
        return True

    def read(self, prompt: str, *, max_new_tokens: int) -> str:
        return self.read_many([prompt], max_new_tokens=max_new_tokens)[0]

    def read_embeds(self, card, prompt: str, skill_text: str, *, max_new_tokens: int) -> str:
        """Answer `prompt` with `card` spliced in where `skill_text` stands (D26).

        The prompt is templated as the `text` presentation's would be, the
        text before and after the skill is embedded through this model's own
        table, and the card, a `(tokens, width)` float array in the authorized
        model's coordinates, takes the skill's place. The width must be this
        model's. Generation is greedy, as in `read`.
        """
        return self.read_embeds_many([(card, prompt, skill_text)], max_new_tokens=max_new_tokens)[0]

    def read_many(self, prompts: Sequence[str], *, max_new_tokens: int) -> list[str]:
        """Every prompt's answer, as one batch through the token path."""
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
        if not prompts:
            self.last_finish_reasons = []
            return []
        self._load()
        embed = self._model.get_input_embeddings()
        device = self._model.device
        rows = [embed(self._ids(self._template(prompt)).to(device)) for prompt in prompts]
        return self._generate(rows, max_new_tokens)

    def read_embeds_many(
        self, items: Sequence[tuple[Any, str, str]], *, max_new_tokens: int
    ) -> list[str]:
        """Every `(card, prompt, skill_text)` item's answer, as one batch through the injection
        path; the cards may differ from row to row."""
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
        if not items:
            self.last_finish_reasons = []
            return []
        self._load()
        import numpy as np
        import torch

        embed = self._model.get_input_embeddings()
        device = self._model.device
        rows = []
        for card, prompt, skill_text in items:
            pre_ids, post_ids = self.splice_ids(prompt, skill_text)
            array = np.asarray(card, dtype=np.float32)
            if array.ndim != 2 or array.shape[1] != embed.weight.shape[1]:
                raise ReaderError(
                    self.entry.reader_id,
                    f"a card of width {array.shape[-1] if array.ndim else '?'} does not fit "
                    f"this model's width {embed.weight.shape[1]}",
                )
            span = torch.tensor(array, device=device, dtype=embed.weight.dtype)
            pre = embed(pre_ids.to(device))
            post = embed(post_ids.to(device))
            rows.append(torch.cat([pre, span, post], dim=0))
        return self._generate(rows, max_new_tokens)

    def splice_ids(self, prompt: str, skill_text: str):
        """The token ids before and after the skill's place in `prompt`, templated as the `text`
        presentation's single user message: what the injection path embeds around a tensor, and
        what a fine-tune on cards (part 3) builds its rows from, so the two layouts are one."""
        before, after = split_prompt(prompt, skill_text)
        text = self._template(before + skill_text + after)
        if text.count(skill_text) != 1:
            raise ReaderError(self.entry.reader_id, "the template did not keep the skill text once")
        pre_text, post_text = text.split(skill_text, 1)
        return self._ids(pre_text), self._ids(post_text)

    def _generate(self, rows: Sequence[Any], max_new_tokens: int) -> list[str]:
        """Greedy continuations of `rows`, each `(n_i, d)` input embeddings, as one left-padded
        batch; one answer and one finish reason per row."""
        import torch

        device = self._model.device
        width = rows[0].shape[1]
        longest = max(row.shape[0] for row in rows)
        embeds = torch.zeros((len(rows), longest, width), dtype=rows[0].dtype, device=device)
        attention = torch.zeros((len(rows), longest), dtype=torch.long, device=device)
        for i, row in enumerate(rows):
            embeds[i, longest - row.shape[0] :] = row
            attention[i, longest - row.shape[0] :] = 1
        eos = _eos_ids(self._model.generation_config.eos_token_id)
        tokenizer = self._tokenizer()
        pad = tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if eos else 0
        _forward_embeds(self._model)
        with torch.inference_mode(), warnings.catch_warnings():
            # The checkpoint's repetition penalty applies to the generated tokens only on both
            # paths, since both generate from embeddings; `generate` says so once per call.
            warnings.filterwarnings("ignore", message=".*repetition_penalty.*inputs_embeds.*")
            output = self._model.generate(
                inputs_embeds=embeds,
                attention_mask=attention,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad,
            )
        # With `inputs_embeds`, `generate` returns the new tokens only; a row that finished
        # before the batch did is padded after its end-of-sequence token.
        answers, reasons = [], []
        for new_tokens in output.tolist():
            cut = next((i + 1 for i, t in enumerate(new_tokens) if t in eos), len(new_tokens))
            kept = new_tokens[:cut]
            reasons.append(finish_reason(kept, eos, max_new_tokens))
            answers.append(tokenizer.decode(kept, skip_special_tokens=True))
        self.last_finish_reasons = reasons
        self.last_finish_reason = reasons[-1]
        return answers

    def render(self, messages: Sequence[Mapping[str, str]]) -> str:
        """`messages` as this model reads them: its chat template, ready for the next assistant
        turn. What `chat_many` generates from, and what a card is fitted under (D41)."""
        self._load()
        return self._tokenizer().apply_chat_template(
            [dict(m) for m in messages], add_generation_prompt=True, tokenize=False
        )

    def chat_many(self, items, *, max_new_tokens: int) -> list[str]:
        """Each conversation's next assistant turn, as one batch (see `Reader.chat_many`): the
        messages rendered through this model's chat template, the tensor spliced in place of the
        skill text where it stands."""
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
        if not items:
            self.last_finish_reasons = []
            return []
        self._load()
        import numpy as np
        import torch

        embed = self._model.get_input_embeddings()
        device = self._model.device
        rows = []
        for messages, tensor, skill_text in items:
            text = self.render(messages)
            if tensor is None:
                rows.append(embed(self._ids(text).to(device)))
                continue
            if skill_text is None or text.count(skill_text) != 1:
                raise ReaderError(
                    self.entry.reader_id, "the conversation must hold the skill text exactly once"
                )
            array = np.asarray(tensor, dtype=np.float32)
            if array.ndim != 2 or array.shape[1] != embed.weight.shape[1]:
                raise ReaderError(
                    self.entry.reader_id,
                    f"a tensor of width {array.shape[-1] if array.ndim else '?'} does not fit "
                    f"this model's width {embed.weight.shape[1]}",
                )
            pre_text, post_text = text.split(skill_text, 1)
            span = torch.tensor(array, device=device, dtype=embed.weight.dtype)
            pre = embed(self._ids(pre_text).to(device))
            post = embed(self._ids(post_text).to(device))
            rows.append(torch.cat([pre, span, post], dim=0))
        return self._generate(rows, max_new_tokens)

    def eos_id(self) -> int:
        """The end-of-sequence token this checkpoint's generation stops at, the first of them:
        what a fine-tune on cards (part 3) ends each label with, so the reader learns to stop."""
        self._load()
        eos = _eos_ids(self._model.generation_config.eos_token_id)
        if not eos:
            eos = _eos_ids(self._tokenizer().eos_token_id)
        if not eos:
            raise ReaderError(self.entry.reader_id, "no end-of-sequence token")
        return eos[0]

    def _template(self, prompt: str) -> str:
        """The chat-templated text for one user message holding `prompt`."""
        return self._tokenizer().apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
        )

    def _tokenizer(self):
        return self._processor

    def _ids(self, text: str):
        return self._tokenizer()(text, add_special_tokens=False, return_tensors="pt").input_ids[0]

    def close(self) -> None:
        if self._model is None:
            return
        self._model = None
        self._processor = None
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()

    def _load(self) -> None:
        if self._model is not None:
            return
        reader_id, revision = self.entry.reader_id, self.entry.revision
        try:
            import torch
            import transformers
        except ImportError as error:
            raise ReaderError(
                reader_id, f"needs the gpu group ({INSTALL_HINT}): {error}"
            ) from error
        if not torch.cuda.is_available():
            raise ReaderError(reader_id, "needs a CUDA GPU, and torch sees none")
        token = _token()
        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                reader_id, revision=revision, token=token
            )
            if getattr(tokenizer, "chat_template", None) is None and self.entry.chat_template_from:
                lender = registry.ALL_READERS[self.entry.chat_template_from]
                tokenizer.chat_template = transformers.AutoTokenizer.from_pretrained(
                    lender.reader_id, revision=lender.revision, token=token
                ).chat_template
            extra = {}
            if self.blocks is not None:
                config = transformers.AutoConfig.from_pretrained(
                    reader_id, revision=revision, token=token
                )
                extra["config"] = blocks_config(config, self.blocks)
            model = getattr(transformers, self.model_class).from_pretrained(
                reader_id,
                revision=revision,
                token=token,
                dtype=torch.bfloat16,
                device_map=_device_map(),
                **extra,
            )
        except Exception as error:
            raise ReaderError(reader_id, _load_failure(error, token)) from error
        model.eval()
        config = model.generation_config
        config.do_sample = False
        config.temperature = None
        config.top_p = None
        config.top_k = None
        self._processor = tokenizer
        self._model = model


class CausalLMReader(HFReader):
    """A plain text model through `AutoModelForCausalLM`: the authorized model and its text
    siblings (§4.3)."""

    model_class = "AutoModelForCausalLM"


class Qwen25VLReader(HFReader):
    """The language side of Qwen2.5-VL (§4.3, D30): the vision model's checkpoint, read through
    its tokenizer with text alone, so only its language blocks are ever run."""

    model_class = "Qwen2_5_VLForConditionalGeneration"


class Gemma3Reader(HFReader):
    """Gemma 3, read with text alone (D37)."""

    model_class = "Gemma3ForConditionalGeneration"


class Gemma4UnifiedReader(HFReader):
    """Gemma 4's unified checkpoints, read with text alone (D37). The 12B has no per-layer
    token embeddings (`hidden_size_per_layer_input` is 0), so injected vectors carry
    everything the token path's embeddings do."""

    model_class = "Gemma4UnifiedForConditionalGeneration"


def _forward_embeds(model) -> None:
    """Let `generate` take `inputs_embeds` on a model whose generation hook passes them on
    through `**kwargs` (Gemma 3, Gemma 4): `generate` looks for the argument by name in the
    hook's signature and refuses otherwise, though the base hook it calls handles them. The
    wrapper names the argument and passes everything on unchanged."""
    import inspect

    hook = model.prepare_inputs_for_generation
    if "inputs_embeds" in inspect.signature(hook).parameters:
        return

    def prepare_inputs_for_generation(input_ids, inputs_embeds=None, **kwargs):
        return hook(input_ids, inputs_embeds=inputs_embeds, **kwargs)

    model.prepare_inputs_for_generation = prepare_inputs_for_generation


READERS: dict[str, type[HFReader]] = {
    "causal-lm": CausalLMReader,
    "qwen2.5-vl": Qwen25VLReader,
    "gemma3": Gemma3Reader,
    "gemma4-unified": Gemma4UnifiedReader,
}
"""The wrapper class for each family, keyed by `registry.Reader.family`."""


def build(entry: registry.Reader, *, blocks: int | None = None) -> HFReader:
    """The wrapper for `entry`, built and not yet loaded; with `blocks`, one that loads only the
    first `blocks` blocks."""
    if entry.family not in READERS:
        raise ReaderError(entry.reader_id, f"no transformers wrapper for family {entry.family!r}")
    return READERS[entry.family](entry, blocks=blocks)
