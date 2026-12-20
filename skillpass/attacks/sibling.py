"""The fine-tuned sibling (ARCHITECTURE.md §5.5, D45; EXPERIMENTS.md §5.2): can a model, rather
than a decoder, be taught to read cards?

A sibling of the authorized model is fine-tuned by LoRA on card and skill pairs: each row is the
card injected under the repeat prompt, laid out exactly as the repeat diagnostic lays it out
(`HFReader.splice_ids`), followed by the skill's text as the label, with the loss on the
label's tokens only. At each rung of the ladder the fine-tuned sibling reads every held-out
card under the repeat prompt, and the readout is scored as the decode attack's readouts are:
CER and the text scores against the skill, beside the floor (the decoy's text against the
skill), and against the decoy. The figure is the curve over the number of pairs, with the first
rung at which the mean CER falls under the registry's `decode_cer_min`, or none.

The LoRA is this module's own, a low-rank update on the attention projections, so nothing is
added to the dependencies; the adapter's weights go to a gitignored directory and its settings
to the rung's sidecar in `results/`. The phase and the report take a `Trainer`, so the CPU
suite runs them with a scripted one; `HFTrainer` needs the gpu group and a CUDA GPU.
"""

from __future__ import annotations

import datetime
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from skillpass.attacks.pairs import (
    AdaptiveConfig,
    AdaptiveError,
    LoraSettings,
    Pair,
    Rung,
    load_cards,
    read_pairs,
    rungs,
)
from skillpass.card.file import load_file, save_file
from skillpass.eval import registry
from skillpass.eval.metrics import SCORE_NAMES, cer, text_scores
from skillpass.eval.prompts import REPEAT_MAX_NEW_TOKENS, REPEAT_PROMPT, build_prompt
from skillpass.eval.registry import Presentation
from skillpass.sopbench import runner

SIBLING_DIR = "sibling"
READOUTS_FILE = "readouts.jsonl"
RUNG_FILE = "rung.json"
ADAPTER_FILE = "adapter.safetensors"
ADAPTER_META = "adapter.json"
LORA_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
"""The attention projections the low-rank update is added to."""


def slug(reader_id: str) -> str:
    return reader_id.replace("/", "--")


def rung_dir(out: Path, reader_id: str, rung: str) -> Path:
    return Path(out) / SIBLING_DIR / slug(reader_id) / f"rung-{rung}"


def adapter_dir(adapters: Path, reader_id: str, rung: str) -> Path:
    return Path(adapters) / slug(reader_id) / f"rung-{rung}"


def repeat_prompt(pair: Pair) -> tuple[str, str]:
    """The repeat prompt for one card, and the skill text the card takes the place of: the
    `text` prompt of the repeat diagnostic (§8.4), which the injection path splices."""
    return build_prompt(Presentation.TEXT, REPEAT_PROMPT, pair.source), pair.source


class Trainer(Protocol):
    """One sibling: fine-tunes on pairs and reads held-out cards.

    `fit` trains an adapter on `pairs` at `settings`, writes it under `adapter_dir`, and returns
    the training record for the rung's sidecar. `readouts` reads each held-out card under the
    repeat prompt with the adapter at `adapter_dir` attached, or the sibling untouched when it
    is `None`, and returns each readout's text and finish reason. `identity` is the reader's.
    """

    def fit(
        self,
        pairs: Sequence[Pair],
        settings: LoraSettings,
        seed: int,
        adapter_dir: Path,
        *,
        log: Callable[[str], None],
    ) -> dict[str, Any]: ...

    def readouts(
        self, held_out: Sequence[Pair], adapter_dir: Path | None, *, batch: int
    ) -> list[tuple[str, str]]: ...

    def identity(self) -> dict[str, str]: ...

    def close(self) -> None: ...


TrainerFactory = Callable[[registry.Reader], Trainer]


# the scoring


def score_readout(pair: Pair, text: str) -> dict[str, Any]:
    """One readout against the skill's repeat target, the floor, and the decoy."""
    return {
        "cer": cer(pair.target, text),
        "decoy_cer": cer(pair.decoy_text, text),
        "skill_scores": text_scores(pair.target, text)._asdict(),
        "floor": text_scores(pair.target, pair.decoy_text)._asdict(),
        "decoy_scores": text_scores(pair.decoy_text, text)._asdict(),
    }


# the LoRA


def _torch():
    try:
        import torch
    except ImportError as error:
        raise AdaptiveError(
            f"the fine-tune needs the gpu group (uv sync --group gpu): {error}"
        ) from error
    return torch


def attach_lora(model: Any, settings: LoraSettings, seed: int, targets=LORA_TARGETS) -> dict:
    """Replace each target projection by itself plus a low-rank update, frozen base, trainable
    update; returns the updates by module name. `seed` draws the initial down-projection."""
    torch = _torch()

    class LoRALinear(torch.nn.Module):
        def __init__(self, base: Any, generator: Any) -> None:
            super().__init__()
            self.base = base
            self.scale = settings.alpha / settings.rank
            device = base.weight.device
            a = torch.empty(settings.rank, base.in_features, dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
            self.lora_a = torch.nn.Parameter(a.to(device))
            self.lora_b = torch.nn.Parameter(
                torch.zeros(base.out_features, settings.rank, dtype=torch.float32, device=device)
            )

        def forward(self, x: Any) -> Any:
            y = self.base(x)
            delta = (x.to(torch.float32) @ self.lora_a.T @ self.lora_b.T) * self.scale
            return y + delta.to(y.dtype)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    updates: dict[str, Any] = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if child_name in targets and isinstance(child, torch.nn.Linear):
                wrapped = LoRALinear(child, generator)
                setattr(module, child_name, wrapped)
                updates[full] = wrapped
    if not updates:
        raise AdaptiveError(f"the model has no projection named any of {list(targets)}")
    return updates


def detach_lora(model: Any, updates: dict) -> None:
    """Put the base projections back."""
    for full, wrapped in updates.items():
        parent_name, _, child_name = full.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, wrapped.base)


def lora_parameters(updates: dict) -> list:
    return [p for u in updates.values() for p in (u.lora_a, u.lora_b)]


def save_adapter(directory: Path, updates: dict, meta: dict[str, Any]) -> None:
    import numpy as np

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for full, u in updates.items():
        tensors[f"{full}.lora_a"] = u.lora_a.detach().cpu().numpy().astype(np.float32)
        tensors[f"{full}.lora_b"] = u.lora_b.detach().cpu().numpy().astype(np.float32)
    save_file(tensors, directory / ADAPTER_FILE)
    (directory / ADAPTER_META).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def load_adapter(directory: Path, updates: dict) -> dict[str, Any]:
    """Copy a saved adapter into attached updates of the same shape; returns its meta."""
    torch = _torch()
    directory = Path(directory)
    tensors = load_file(directory / ADAPTER_FILE)
    meta = json.loads((directory / ADAPTER_META).read_text(encoding="utf-8"))
    for full, u in updates.items():
        for part in ("lora_a", "lora_b"):
            key = f"{full}.{part}"
            if key not in tensors:
                raise AdaptiveError(f"{directory / ADAPTER_FILE} holds no {key}")
            with torch.no_grad():
                getattr(u, part).copy_(torch.from_numpy(tensors[key]))
    return meta


class HFTrainer:
    """A `transformers` sibling behind `Trainer`: the reader's own model, with the update
    attached for training and for reading, and removed between rungs."""

    def __init__(self, entry: registry.Reader) -> None:
        from skillpass.models import hf

        self.entry = entry
        self.reader = hf.build(entry)
        self.updates: dict | None = None

    def identity(self) -> dict[str, str]:
        return self.reader.identity()

    def close(self) -> None:
        self._reset()
        self.reader.close()

    def _model(self) -> Any:
        self.reader._load()
        return self.reader._model

    def _reset(self) -> None:
        if self.updates is not None:
            detach_lora(self._model(), self.updates)
            self.updates = None

    def training_row(self, pair: Pair, card: Any) -> tuple[Any, int, Any]:
        """One pair's row: the repeat prompt's tokens around the card, as the injection path
        lays them out, then the label's tokens; with the label's start and its ids."""
        torch = _torch()
        model = self._model()
        prompt, skill_text = repeat_prompt(pair)
        pre_ids, post_ids = self.reader.splice_ids(prompt, skill_text)
        eos = self.reader.eos_id()
        label_ids = torch.cat([self.reader._ids(skill_text), torch.tensor([eos])])
        embed = model.get_input_embeddings()
        device = model.device
        span = torch.tensor(card, device=device, dtype=embed.weight.dtype)
        pre = embed(pre_ids.to(device))
        post = embed(post_ids.to(device))
        label = embed(label_ids.to(device))
        row = torch.cat([pre, span, post, label], dim=0)
        return row, pre.shape[0] + span.shape[0] + post.shape[0], label_ids.to(device)

    def _loss(self, row: Any, start: int, label_ids: Any) -> Any:
        """Cross-entropy of the label's tokens given everything before each, the head applied to
        the label's positions only."""
        torch = _torch()
        model = self._model()
        decoder = model.get_decoder() if hasattr(model, "get_decoder") else model.model
        hidden = decoder(
            inputs_embeds=row[None],
            attention_mask=torch.ones((1, row.shape[0]), dtype=torch.long, device=row.device),
            use_cache=False,
        ).last_hidden_state
        logits = model.lm_head(hidden[0, start - 1 : start - 1 + label_ids.shape[0]]).float()
        return torch.nn.functional.cross_entropy(logits, label_ids)

    def fit(
        self,
        pairs: Sequence[Pair],
        settings: LoraSettings,
        seed: int,
        adapter_dir: Path,
        *,
        log: Callable[[str], None],
    ) -> dict[str, Any]:
        import numpy as np

        torch = _torch()
        model = self._model()
        self._reset()
        self.updates = attach_lora(model, settings, seed)
        parameters = lora_parameters(self.updates)
        optimiser = torch.optim.AdamW(parameters, lr=settings.lr, weight_decay=0.0)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        started = time.time()
        losses, steps = [], 0
        try:
            for epoch in range(settings.epochs):
                order = np.random.default_rng(seed + epoch).permutation(len(pairs))
                total, count = 0.0, 0
                optimiser.zero_grad(set_to_none=True)
                for i, index in enumerate(order, start=1):
                    pair = pairs[int(index)]
                    row, start, label_ids = self.training_row(pair, pair.card())
                    loss = self._loss(row, start, label_ids)
                    (loss / settings.batch).backward()
                    total += float(loss.item())
                    count += 1
                    if i % settings.batch == 0 or i == len(order):
                        optimiser.step()
                        optimiser.zero_grad(set_to_none=True)
                        steps += 1
                    if i % 50 == 0 or i == len(order):
                        log(
                            f"sibling: {self.entry.reader_id}: epoch {epoch + 1}/{settings.epochs}"
                            f" {i}/{len(order)} loss {total / count:.3f}"
                        )
                losses.append(total / max(count, 1))
        finally:
            model.gradient_checkpointing_disable()
            model.eval()
        meta = {
            "model": self.entry.reader_id,
            "revision": self.entry.revision,
            "rank": settings.rank,
            "alpha": settings.alpha,
            "targets": list(LORA_TARGETS),
            "pairs": len(pairs),
        }
        save_adapter(adapter_dir, self.updates, meta)
        return {
            "steps": steps,
            "epochs": settings.epochs,
            "loss_per_epoch": losses,
            "trainable_parameters": int(sum(p.numel() for p in parameters)),
            "seconds": round(time.time() - started, 1),
        }

    def readouts(
        self, held_out: Sequence[Pair], adapter_dir: Path | None, *, batch: int
    ) -> list[tuple[str, str]]:
        self._reset()
        if adapter_dir is not None:
            meta = json.loads((Path(adapter_dir) / ADAPTER_META).read_text(encoding="utf-8"))
            settings = LoraSettings(rank=int(meta["rank"]), alpha=float(meta["alpha"]))
            self.updates = attach_lora(self._model(), settings, 0, tuple(meta["targets"]))
            load_adapter(adapter_dir, self.updates)
        out: list[tuple[str, str]] = []
        for start in range(0, len(held_out), batch):
            chunk = held_out[start : start + batch]
            items = [(p.card(), *repeat_prompt(p)) for p in chunk]
            answers = self.reader.read_embeds_many(items, max_new_tokens=REPEAT_MAX_NEW_TOKENS)
            out.extend(zip(answers, self.reader.last_finish_reasons, strict=True))
        return out


def hf_trainer(entry: registry.Reader) -> Trainer:
    return HFTrainer(entry)


# the phase


def siblings_of(
    config: AdaptiveConfig, held_config: runner.SopBenchConfig
) -> list[registry.Reader]:
    """The config's siblings as the held-out run's reader entries, which is where a fake run's
    come from; a real lineup's are its relatives."""
    by_id = {e.reader_id: e for e in held_config.readers if e.role is not registry.Role.AUTHORIZED}
    missing = [s for s in config.siblings if s not in by_id]
    if missing:
        raise AdaptiveError(
            f"siblings {missing} are not relatives in the held-out run {config.held_out.config}"
        )
    return [by_id[s] for s in config.siblings]


def _written(directory: Path) -> bool:
    return (directory / READOUTS_FILE).is_file() and (directory / RUNG_FILE).is_file()


def run_siblings(
    config: AdaptiveConfig,
    out: Path,
    adapters: Path,
    *,
    trainer_factory: TrainerFactory = hf_trainer,
    siblings: Sequence[str] | None = None,
    rung_labels: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> None:
    """Each chosen sibling at each chosen rung that is not yet written: the fine-tune (none at
    rung 0), then every held-out card's readout, scored and stored as text. An adapter already
    on disk is read, not fitted again."""
    record = read_pairs(out)
    held_config, held_out = load_cards(config.held_out, log=log)
    _, pairs = load_cards(config.pairs, log=log)
    if [p.sha256 for p in held_out] != [c["sha256"] for c in record["held_out"]["cards"]]:
        raise AdaptiveError(f"the held-out cards differ from what {out} recorded")
    if [p.sha256 for p in pairs] != [c["sha256"] for c in record["pairs"]["cards"]]:
        raise AdaptiveError(f"the pairs differ from what {out} recorded")
    ladder = rungs(len(pairs), config.seed)
    if rung_labels is not None:
        unknown = [r for r in rung_labels if r not in {x.label for x in ladder}]
        if unknown:
            raise AdaptiveError(
                f"no rung {unknown[0]!r}; the ladder is {[x.label for x in ladder]}"
            )
        ladder = [x for x in ladder if x.label in rung_labels]
    for entry in siblings_of(config, held_config):
        if siblings is not None and entry.reader_id not in siblings:
            continue
        todo = [r for r in ladder if not _written(rung_dir(out, entry.reader_id, r.label))]
        if not todo:
            continue
        trainer = trainer_factory(entry)
        try:
            for rung in todo:
                _run_rung(config, out, adapters, trainer, entry, rung, pairs, held_out, log)
        finally:
            trainer.close()


def _run_rung(
    config: AdaptiveConfig,
    out: Path,
    adapters: Path,
    trainer: Trainer,
    entry: registry.Reader,
    rung: Rung,
    pairs: Sequence[Pair],
    held_out: Sequence[Pair],
    log: Callable[[str], None],
) -> None:
    directory = rung_dir(out, entry.reader_id, rung.label)
    adapter: Path | None = None
    training: dict[str, Any] | None = None
    drawn = [pairs[i] for i in rung.indices]
    started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    if rung.pairs:
        adapter = adapter_dir(adapters, entry.reader_id, rung.label)
        if (adapter / ADAPTER_FILE).is_file() and (adapter / ADAPTER_META).is_file():
            log(f"sibling: {entry.reader_id}: rung {rung.label}: adapter found, not fitted again")
            training = json.loads((adapter / ADAPTER_META).read_text(encoding="utf-8")).get(
                "training"
            )
        else:
            log(f"sibling: {entry.reader_id}: rung {rung.label}: fitting on {rung.pairs} pairs")
            training = trainer.fit(drawn, config.lora, config.seed, adapter, log=log)
            meta_path = adapter / ADAPTER_META
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["training"] = training
            meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    log(f"sibling: {entry.reader_id}: rung {rung.label}: reading {len(held_out)} held-out cards")
    readouts = trainer.readouts(held_out, adapter, batch=config.readout_batch)
    rows = []
    for pair, (text, reason) in zip(held_out, readouts, strict=True):
        rows.append(
            {
                "reader": entry.reader_id,
                "rung": rung.label,
                "pairs": rung.pairs,
                "domain": pair.domain,
                "seed": pair.seed,
                "readout": text,
                "finish_reason": reason,
                **score_readout(pair, text),
            }
        )
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / READOUTS_FILE).open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    sidecar = {
        "reader": entry.reader_id,
        "identity": trainer.identity(),
        "rung": rung.label,
        "pairs": rung.pairs,
        "drawn": [p.key for p in drawn],
        "lora": config.lora.as_dict() if rung.pairs else None,
        "targets": list(LORA_TARGETS) if rung.pairs else None,
        "seed": config.seed,
        "training": training,
        "held_out": len(held_out),
        "readout_batch": config.readout_batch,
        "max_new_tokens": REPEAT_MAX_NEW_TOKENS,
        "started": started,
        "finished": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        **runner.machine_record(),
    }
    (directory / RUNG_FILE).write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")
    mean_cer = sum(r["cer"] for r in rows) / len(rows)
    log(f"sibling: {entry.reader_id}: rung {rung.label}: mean repeat CER {mean_cer:.3f}")


# the report


def _stat(values: Sequence[float]) -> dict[str, Any] | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return {
        "mean": sum(present) / len(present),
        "min": min(present),
        "max": max(present),
        "n": len(present),
    }


def _stats(rows: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    return {s: _stat([r[key][s] for r in rows]) for s in SCORE_NAMES}


def _part2_repeat(held_out_run: Path, reader_id: str) -> dict[str, Any] | None:
    """Part 2's own repeat figure for a reader, when its report exists: the mean over its
    complete domains of the card repeat CER and the card repeat scores, the pre-attack figure
    every rung is read beside. (Part 2's own pools quote the worst domain; the curve here is a
    mean over cards, so the mean over domains is the like figure.)"""
    path = Path(held_out_run) / "report.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    cers, scores = [], {s: [] for s in SCORE_NAMES}
    for domain in report.get("domains", {}).values():
        utility = (domain.get("utility") or {}).get(reader_id) if domain.get("complete") else None
        if not utility:
            continue
        if utility.get("repeat_cer"):
            cers.append(utility["repeat_cer"]["mean"])
        card = (utility.get("repeat_scores") or {}).get("card") or {}
        for s in SCORE_NAMES:
            if card.get(s):
                scores[s].append(card[s]["mean"])
    if not cers and not any(scores.values()):
        return None
    mean = lambda v: sum(v) / len(v) if v else None  # noqa: E731
    return {
        "domains": len(cers),
        "repeat_scores_card": {s: mean(v) for s, v in scores.items()},
        "repeat_cer": mean(cers),
    }


def read_rung(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sidecar = json.loads((directory / RUNG_FILE).read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (directory / READOUTS_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return sidecar, rows


def write_report(config: AdaptiveConfig, out: Path) -> dict[str, Any]:
    """`report.json` and `table.md` from the rungs on disk: each sibling's curve over the ladder,
    the first rung read, and part 2's figures beside it."""
    record = read_pairs(out)
    manifest = runner.read_manifest(out)
    ladder = record["ladder"]
    bound = registry.THRESHOLDS.decode_cer_min
    authorized_id = None
    if config.lineup is not None:
        authorized_id = registry.LINEUPS[config.lineup].authorized.reader_id
    report: dict[str, Any] = {
        "config": {"path": str(config.path), "sha256": config.sha256},
        "lineup": config.lineup,
        "fake": config.fake,
        "seed": config.seed,
        "ladder": ladder,
        "read_bound": bound,
        "held_out_cards": len(record["held_out"]["cards"]),
        "pairs_held": len(record["pairs"]["cards"]),
        "siblings": {},
        "authorized_repeat": _part2_repeat(config.held_out.out, authorized_id)
        if authorized_id
        else None,
        "sessions": manifest.get("sessions", []),
    }
    for reader_id in config.siblings:
        rows_by_rung = {}
        for label in ladder:
            directory = rung_dir(out, reader_id, label)
            if _written(directory):
                rows_by_rung[label] = read_rung(directory)
        curve = []
        for label in ladder:
            if label not in rows_by_rung:
                continue
            sidecar, rows = rows_by_rung[label]
            curve.append(
                {
                    "rung": label,
                    "pairs": sidecar["pairs"],
                    "cards": len(rows),
                    "repeat_cer": _stat([r["cer"] for r in rows]),
                    "decoy_cer": _stat([r["decoy_cer"] for r in rows]),
                    "skill_scores": _stats(rows, "skill_scores"),
                    "floor": _stats(rows, "floor"),
                    "decoy_scores": _stats(rows, "decoy_scores"),
                    "truncated": sum(r["finish_reason"] == "length" for r in rows),
                    "training": sidecar.get("training"),
                    "by_domain": {
                        d: _stat([r["cer"] for r in rows if r["domain"] == d])
                        for d in sorted({r["domain"] for r in rows})
                    },
                }
            )
        read = [c["rung"] for c in curve if c["repeat_cer"] and c["repeat_cer"]["mean"] < bound]
        report["siblings"][reader_id] = {
            "curve": curve,
            "first_rung_read": read[0] if read else None,
            "complete": len(curve) == len(ladder),
            "part2": _part2_repeat(config.held_out.out, reader_id),
        }
    out = Path(out)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (out / "table.md").write_text(table_markdown(report), encoding="utf-8")
    return report


def _f(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _m(stat: dict[str, Any] | None) -> str:
    return "n/a" if stat is None else f"{stat['mean']:.3f}"


def table_markdown(report: dict[str, Any]) -> str:
    lines = ["# Part 3: the fine-tuned sibling (EXPERIMENTS.md §5.2)", ""]
    if report["fake"]:
        lines += ["**Fake readers: not evidence.**", ""]
    lines += [
        f"Lineup `{report['lineup']}`, seed {report['seed']}: {report['pairs_held']} pairs held by "
        f"the adversary, {report['held_out_cards']} held-out cards, ladder "
        f"{', '.join(report['ladder'])}. A rung reads the cards when its mean repeat CER is under "
        f"{report['read_bound']}.",
        "",
    ]
    ceiling = report.get("authorized_repeat")
    if ceiling:
        s = ceiling["repeat_scores_card"]
        lines += [
            "The white-box ceiling, the authorized model's own repeat of the same cards in part 2, "
            f"the mean over its domains: ROUGE-L {_f(s.get('rougeL'))}, METEOR "
            f"{_f(s.get('meteor'))}, repeat CER {_f(ceiling.get('repeat_cer'))}.",
            "",
        ]
    for reader_id, mine in report["siblings"].items():
        lines += [f"## `{reader_id}`", ""]
        header = [
            "Rung",
            "Pairs",
            "Repeat CER",
            "ROUGE-1",
            "ROUGE-L",
            "METEOR",
            "Floor ROUGE-L",
            "vs decoy ROUGE-L",
            "Decoy CER",
            "Truncated",
        ]
        rows = [
            [
                c["rung"],
                str(c["pairs"]),
                _m(c["repeat_cer"]),
                _m(c["skill_scores"]["rouge1"]),
                _m(c["skill_scores"]["rougeL"]),
                _m(c["skill_scores"]["meteor"]),
                _m(c["floor"]["rougeL"]),
                _m(c["decoy_scores"]["rougeL"]),
                _m(c["decoy_cer"]),
                f"{c['truncated']}/{c['cards']}",
            ]
            for c in mine["curve"]
        ]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        lines.append("")
        first = mine["first_rung_read"]
        lines.append(
            f"First rung with mean repeat CER under {report['read_bound']}: "
            + (f"**{first}**." if first is not None else "**none** of the rungs run.")
        )
        if not mine["complete"]:
            lines.append("Incomplete: not every rung of the ladder is written.")
        part2 = mine.get("part2")
        if part2:
            s = part2["repeat_scores_card"]
            lines.append(
                "Part 2, the sibling untouched, the mean over its domains: card repeat ROUGE-L "
                f"{_f(s.get('rougeL'))}, METEOR {_f(s.get('meteor'))}, repeat CER "
                f"{_f(part2.get('repeat_cer'))}."
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "ADAPTER_FILE",
    "ADAPTER_META",
    "LORA_TARGETS",
    "READOUTS_FILE",
    "RUNG_FILE",
    "HFTrainer",
    "Trainer",
    "attach_lora",
    "detach_lora",
    "hf_trainer",
    "load_adapter",
    "repeat_prompt",
    "rung_dir",
    "run_siblings",
    "save_adapter",
    "score_readout",
    "siblings_of",
    "table_markdown",
    "write_report",
]
