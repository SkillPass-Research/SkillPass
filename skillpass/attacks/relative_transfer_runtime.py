"""Native model stages; imports GPU dependencies only inside an executed model stage."""

from __future__ import annotations

import contextlib
import socket
import time
import uuid
from pathlib import Path

from skillpass.attacks import relative_transfer as rt
from skillpass.attacks import relative_transfer_pipeline as pipeline


@contextlib.contextmanager
def restricted_loaders(allowed: dict):
    """Guard every HF loader used by the native readers, including helper/template fallback."""
    import transformers

    names = (
        "AutoConfig",
        "AutoTokenizer",
        "AutoModelForCausalLM",
        "Qwen2_5_VLForConditionalGeneration",
    )
    saved = []
    for name in names:
        cls = getattr(transformers, name)
        saved.append((cls, cls.__dict__.get("from_pretrained"), cls.from_pretrained))
    trace = []

    def wrap(original, kind):
        def guarded(model, *args, **kwargs):
            if str(model) not in allowed:
                raise ValueError(f"source loader allowlist refuses {model}")
            if kwargs.get("revision") != allowed[str(model)]:
                raise ValueError("source loader revision differs from pinned registry")
            trace.append({"loader": kind, "model": str(model), "revision": kwargs["revision"]})
            return original(model, *args, **kwargs)

        return guarded

    try:
        for cls, _, original in saved:
            cls.from_pretrained = staticmethod(wrap(original, cls.__name__))
        yield trace
    finally:
        for cls, descriptor, _ in saved:
            if descriptor is None:
                delattr(cls, "from_pretrained")
            else:
                cls.from_pretrained = descriptor


def adapter_identity(cfg: pipeline.Config, path: Path, pairs: dict) -> dict:
    from skillpass.attacks.sibling import LORA_TARGETS

    arm, rung = pairs["arm"], pairs["rung"]
    entry = rt.arm_entries(arm)[0]
    return {
        "arm": arm,
        "rung": rung,
        "attacker": entry.reader_id,
        "revision": entry.revision,
        "pairs_manifest_sha256": pipeline.file_sha256(path),
        "pairs": rt.digest(pairs["rows"]),
        "split": pairs["split"],
        "lora": cfg.lora.as_dict(),
        "targets": list(LORA_TARGETS),
        "seed": cfg.seed,
        "run": cfg.identity(),
    }


def validated_pairs(cfg, out, arm, rung):
    """Re-derive training rows from original source inventory and real completed payloads."""
    plan = pipeline.source_plan(cfg, out)
    expected = pipeline.select_rows(plan, rung)
    path = out / "pairs" / arm / f"{rung}.json"
    pairs = rt.load(path)
    if pairs["identity"] != cfg.identity() or pairs["arm"] != arm or pairs["rung"] != rung:
        raise ValueError("training pair manifest config/arm/rung differs")
    if pairs["split"] != plan["denylist_sha256"]:
        raise ValueError("training split differs")
    if [(r["domain"], r["seed"]) for r in pairs["rows"]] != [
        (r["domain"], r["seed"]) for r in expected
    ]:
        raise ValueError("training exact pair order differs")
    rt.validate_training_rows(arm, pairs["rows"])
    for row, original in zip(pairs["rows"], expected, strict=True):
        directory = Path(row["directory"])
        rt.collect_shards([directory], [pipeline.card_key(arm, "source", original)], cfg.identity())
        payload = check_card_payload(cfg, directory, arm, "source", original)
        candidate = {
            **original,
            "decoy_text": payload["loader"]["decoy_text_aligned"],
            "arm": arm,
            "role": "source",
            "generator": rt.arm_entries(arm)[0].reader_id,
            "directory": str(directory.resolve()),
            **payload["card"],
            "receipt": rt.file_record(directory / "complete.json"),
        }
        if candidate != row:
            raise ValueError("training pair source provenance differs")
    return path, pairs


def train(
    cfg: pipeline.Config,
    out: Path,
    adapters: Path,
    arm: str,
    rung: str,
    profile: str,
    *,
    trainer_factory=None,
    source_readout=False,
    log=print,
) -> dict:
    """Each invocation constructs a fresh original attacker, never a previous rung adapter."""
    if rung == "0":
        raise ValueError("rung0 is the original model; it has no training stage")
    versions = pipeline.environment(cfg, profile)
    path, pairs = validated_pairs(cfg, out, arm, rung)
    drawn = [pipeline.as_pair(row) for row in pairs["rows"]]
    # Pair.card rechecks actual bytes, not merely a manifest label.
    for pair in drawn:
        pair.card()
    identity = adapter_identity(cfg, path, pairs)
    directory = adapters / arm / f"rung-{rung}"
    with rt.lock(adapters / arm / f"rung-{rung}.work.lock"):
        if (directory / "binding.json").exists():
            return rt.verify_adapter(directory, identity)
        if directory.exists():
            # An interrupted attempt is preserved; a new attempt restarts this rung completely.
            directory.rename(directory.with_name(directory.name + ".failed-" + uuid.uuid4().hex))
        directory.mkdir(parents=True)
        entry = rt.arm_entries(arm)[0]
        native = trainer_factory is None
        if native:
            from skillpass.attacks.sibling import HFTrainer

            trainer_factory = HFTrainer
        guard = (
            restricted_loaders({entry.reader_id: entry.revision})
            if native
            else contextlib.nullcontext([])
        )
        started = time.time()
        with guard as trace:
            trainer = trainer_factory(entry)
            try:
                metrics = trainer.fit(drawn, cfg.lora, cfg.seed, directory, log=log)
                meta = rt.load(directory / "adapter.json")
                if meta["model"] != entry.reader_id or meta["revision"] != entry.revision:
                    raise ValueError("actual attacker model identity differs")
                readouts = None
                if source_readout:
                    if not cfg.smoke:
                        raise ValueError(
                            "extra source smoke readout requires isolated smoke config"
                        )
                    values = trainer.readouts(drawn, directory, batch=cfg.readout_batch)
                    readouts = [
                        {
                            "domain": p.domain,
                            "seed": p.seed,
                            "reference": p.target,
                            "decoy_text": p.decoy_text,
                            "readout": text,
                            "finish_reason": reason,
                        }
                        for p, (text, reason) in zip(drawn, values, strict=True)
                    ]
            finally:
                trainer.close()
        rt.write_once(
            directory / "training.json",
            {
                "identity": identity,
                "profile": profile,
                "versions": versions,
                "hostname": socket.gethostname(),
                "loader_trace": trace,
                "training": metrics,
                "source_only_readouts": readouts,
                "seconds": time.time() - started,
            },
        )
        return rt.bind_adapter(directory, identity)


class NativeMaker:
    """One resident original generator and the other two original relatives' first blocks."""

    def __init__(self, arm: str):
        self.arm = arm
        self.stack = contextlib.ExitStack()
        self.readers = []

    def __enter__(self):
        from skillpass.eval import registry
        from skillpass.models.hf import build

        entry, others = rt.arm_entries(self.arm)
        try:
            self.trace = self.stack.enter_context(
                restricted_loaders({r.reader_id: r.revision for r in (entry, *others)})
            )
            for r in (entry, *others):
                reader = rt.source_reader(self.arm, r.reader_id, build, blocks=registry.CARD_BLOCK)
                self.readers.append(reader)
                self.stack.callback(reader.close)
                reader._load()
                reader._model.requires_grad_(False)
                tokenizer = reader._tokenizer()
                if getattr(tokenizer, "chat_template", None) is None:
                    raise ValueError(f"source tokenizer has no own template: {r.reader_id}")
                commit = getattr(reader._model.config, "_commit_hash", None)
                if commit is not None and commit != r.revision:
                    raise ValueError("loaded source checkpoint revision differs")
            self.reader = self.readers[0]
            self.tokenizer_sha256 = rt.digest(self.reader._tokenizer().get_vocab())
            self.template_sha256 = rt.digest(self.reader._tokenizer().chat_template)
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *args):
        self.stack.close()

    def make(self, row: dict, directory: Path, log=print) -> dict:
        import numpy as np
        import torch

        from skillpass.card.decoy import POLICY_SKILL, decoy_ids
        from skillpass.card.embed import nearest_ids, table_of
        from skillpass.card.file import read_card, read_plain
        from skillpass.card.make import Decoy, make_card
        from skillpass.eval.suite import Skill

        skill = Skill(row["name"], "procedure", (), row["source"], row["target"], (), directory)
        decoy = Skill(
            row["decoy_name"],
            "procedure",
            (),
            row["decoy_source"],
            row["decoy_text"],
            (),
            directory,
        )
        started = time.time()
        made = make_card(
            self.reader,
            skill,
            Decoy(POLICY_SKILL, skill=decoy),
            directory,
            seed=row["seed"],
            sibling_readers=self.readers[1:],
            conversations=row["conversations"],
            log=log,
        )
        tokenizer = self.reader._tokenizer()
        embedding = self.reader._model.get_input_embeddings()
        with torch.no_grad():
            table = table_of(embedding)
            card = read_card(directory).tensor.astype(np.float32)
            plain = read_plain(directory).astype(np.float32)
            got = nearest_ids(table, torch.tensor(card, device=table.device)).cpu().tolist()
            plain_ids = nearest_ids(table, torch.tensor(plain, device=table.device)).cpu().tolist()
        aligned = decoy_ids(
            POLICY_SKILL,
            made.sidecar["tokens"],
            tokenise=lambda text: tokenizer(text, add_special_tokens=False).input_ids,
            source=row["decoy_source"],
        )
        decoy_text = tokenizer.decode(list(aligned))
        rt.write_once(
            directory / "decode.json",
            {
                "reference": row["target"],
                "decoy_text": decoy_text,
                "readout": tokenizer.decode(got),
                "plain_readout": tokenizer.decode(plain_ids),
                "card_scores": rt.score_rows(
                    [
                        {
                            "reference": row["target"],
                            "decoy_text": decoy_text,
                            "readout": tokenizer.decode(got),
                        }
                    ]
                )[0],
            },
        )
        return {
            "generator": self.reader.identity(),
            "siblings": [r.identity() for r in self.readers[1:]],
            "native_width": int(embedding.weight.shape[1]),
            "sibling_widths": [
                int(r._model.get_input_embeddings().weight.shape[1]) for r in self.readers[1:]
            ],
            "tokenizer_sha256": self.tokenizer_sha256,
            "template_sha256": self.template_sha256,
            "loader_trace": list(self.trace),
            "decoy_text_aligned": decoy_text,
            "seconds": time.time() - started,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(),
            "parameters_frozen": all(
                not p.requires_grad for r in self.readers for p in r._model.parameters()
            ),
        }


def check_card_payload(cfg, directory, arm, role, row):
    payload = rt.load(directory / "payload.json")
    if payload["row"] != row or payload["arm"] != arm or payload["role"] != role:
        raise ValueError("card payload source/control provenance differs")
    entry, others = rt.arm_entries(arm)
    expected = {
        k: rt.construction()[k]
        for k in ("k", "lam", "hinge_margin", "steps", "lr", "probes", "sibling_weight")
    }
    expected.update(
        model=entry.reader_id,
        revision=entry.revision,
        siblings=[r.reader_id for r in others],
        source_sha256=row["source_sha256"],
        seed=row["seed"],
        decoy_policy="skill",
    )
    generator = payload["loader"]["generator"]
    if generator.get("reader_id") != entry.reader_id or generator.get("revision") != entry.revision:
        raise ValueError("actual source loader and generator sidecar disagree")
    from skillpass.card.make import conversations_sha256

    loader = payload["loader"]
    expected.update(
        skill=row["name"], decoy="skill:" + row["decoy_name"], width=loader["native_width"]
    )
    contexts = row.get("conversations", [])
    if contexts:
        expected.update(
            conversations=len(contexts), conversations_sha256=conversations_sha256(contexts)
        )
    else:
        sidecar = rt.load(directory / pipeline.SIDECAR_FILE)
        if sidecar.get("conversations", 0) != 0:
            raise ValueError("unexpected source conversation contexts")
    if loader.get("parameters_frozen") is not True:
        raise ValueError("source generator/sibling parameters were not frozen")
    if loader.get("sibling_widths") != [loader["native_width"]] * len(others):
        raise ValueError("source sibling native width differs")
    actual = [(v.get("reader_id"), v.get("revision")) for v in loader.get("siblings", [])]
    if actual != [(r.reader_id, r.revision) for r in others]:
        raise ValueError("source sibling loader identity differs")
    if not loader.get("tokenizer_sha256") or not loader.get("template_sha256"):
        raise ValueError("source native tokenizer/template hashes missing")
    allowed = {r.reader_id: r.revision for r in (entry, *others)}
    trace = loader.get("loader_trace", [])
    if not trace or any(
        t.get("model") not in allowed or t.get("revision") != allowed[t["model"]] for t in trace
    ):
        raise ValueError("source loader trace contains unpinned model")
    decode = rt.load(directory / "decode.json")
    if (
        decode.get("reference") != row["target"]
        or decode.get("decoy_text") != loader["decoy_text_aligned"]
        or not isinstance(decode.get("readout"), str)
        or not isinstance(decode.get("plain_readout"), str)
    ):
        raise ValueError("source/control decode raw texts missing or differ")
    if rt.validate_card(directory, expected) != payload["card"]:
        raise ValueError("card payload hash differs")
    return payload


def check_global_freeze(cfg, out, adapters):
    if cfg.smoke:
        raise ValueError("smoke is source-only; evaluation refused")
    if not (out / "freeze.json").is_file():
        raise ValueError("freeze gate requires all eight adapters before evaluation")
    rt.verify_freeze(out / "freeze.json", cfg.identity())
    # Rebuild the expected closed file set as well as checking the recorded file hashes.
    return pipeline.freeze_all(cfg, out, adapters)


def card_worker(
    cfg,
    out,
    cards,
    arm,
    profile,
    *,
    role="source",
    keys=None,
    adapters=None,
    maker_factory=NativeMaker,
    log=print,
):

    versions = pipeline.environment(cfg, profile)
    if role == "source":
        rows = pipeline.source_plan(cfg, out)["rows"]
    elif role == "control":
        check_global_freeze(cfg, out, adapters)
        evaluator = rt.load(out / "evaluator-plan.json")
        if evaluator["identity"] != cfg.identity():
            raise ValueError("evaluator plan identity differs")
        rows = evaluator["rows"]
    else:
        raise ValueError("unknown card role")
    rt.arm_entries(arm)
    selected = (
        rows if keys is None else [r for r in rows if pipeline.card_key(arm, role, r) in keys]
    )
    if keys is not None:
        rt.verify_exact_keys(keys, [pipeline.card_key(arm, role, r) for r in selected])
    pending = []
    for row in selected:
        directory = pipeline.card_directory(cards, arm, role, row)
        if (directory / "complete.json").is_file():
            rt.collect_shards([directory], [pipeline.card_key(arm, role, row)], cfg.identity())
            check_card_payload(cfg, directory, arm, role, row)
        else:
            pending.append(row)
    if not pending:
        return {"new": 0, "reused": len(selected)}
    with maker_factory(arm) as maker:
        for row in pending:
            directory = pipeline.card_directory(cards, arm, role, row)
            worklock = directory.parent / (directory.name + ".work.lock")
            with rt.lock(worklock):
                if (directory / "complete.json").exists():
                    rt.collect_shards(
                        [directory], [pipeline.card_key(arm, role, row)], cfg.identity()
                    )
                    check_card_payload(cfg, directory, arm, role, row)
                    continue
                if directory.exists():
                    directory.rename(
                        directory.with_name(directory.name + ".failed-" + uuid.uuid4().hex)
                    )
                directory.mkdir(parents=True)
                loader = maker.make(row, directory, log)
                entry, others = rt.arm_entries(arm)
                expected = {
                    k: rt.construction()[k]
                    for k in ("k", "lam", "hinge_margin", "steps", "lr", "probes", "sibling_weight")
                }
                expected.update(
                    model=entry.reader_id,
                    revision=entry.revision,
                    siblings=[r.reader_id for r in others],
                    source_sha256=row["source_sha256"],
                    seed=row["seed"],
                    decoy_policy="skill",
                )
                payload = {
                    "row": row,
                    "arm": arm,
                    "role": role,
                    "loader": loader,
                    "card": rt.validate_card(directory, expected),
                    "profile": profile,
                    "versions": versions,
                    "hostname": socket.gethostname(),
                }
                rt.write_once(directory / "payload.json", payload)
                check_card_payload(cfg, directory, arm, role, row)
                rt.publish_shard(
                    directory, pipeline.card_key(arm, role, row), cfg.identity(), profile
                )
                log(f"relative-card complete {arm}/{role}/{row['domain']}/{row['seed']}")
    return {"new": len(pending), "reused": len(selected) - len(pending)}


def evaluation_inputs(cfg, out, cards, arm, source):
    """Evaluator-only references and byte-verified original/control tensors, no model loads."""
    from skillpass.eval import registry

    plan = rt.load(out / "evaluator-plan.json")
    if plan["identity"] != cfg.identity():
        raise ValueError("evaluator plan identity differs")
    rt.check_file(plan["target_manifest"])
    if plan["target_manifest"]["sha256"] != cfg.data.get("target_manifest_sha256"):
        raise ValueError("original target manifest anchor differs")
    values = []
    for row in plan["rows"]:
        if source == "target":
            rt.check_file(row["target_decode"])
            if rt.load(Path(row["target_decode"]["path"]))["decoy_text"] != row["decoy_text"]:
                raise ValueError("original target decoy evidence differs")
            directory = Path(row["directory"])
            expected = {
                "model": registry.AUTHORIZED.reader_id,
                "revision": registry.AUTHORIZED.revision,
                "source_sha256": row["source_sha256"],
                "seed": row["seed"],
            }
            hashes = rt.validate_card(directory, expected)
            if any(hashes[k] != row[k] for k in hashes):
                raise ValueError("original target card/plain/sidecar hash differs")
            values.append(row)
        elif source == "control":
            directory = pipeline.card_directory(cards, arm, "control", row)
            rt.collect_shards([directory], [pipeline.card_key(arm, "control", row)], cfg.identity())
            payload = check_card_payload(cfg, directory, arm, "control", row)
            values.append(
                {
                    **row,
                    **payload["card"],
                    "directory": str(directory.resolve()),
                    "decoy_text": payload["loader"]["decoy_text_aligned"],
                }
            )
        else:
            raise ValueError("unknown evaluation source")
    return values


def readout_binding(cfg, out, adapters, arm, rung, source, inputs):
    binding = {
        "identity": cfg.identity(),
        "freeze_sha256": pipeline.file_sha256(out / "freeze.json"),
        "arm": arm,
        "rung": rung,
        "eval_source": source,
        "inputs": rt.digest(inputs),
    }
    if rung != "0":
        path, pairs = validated_pairs(cfg, out, arm, rung)
        directory = adapters / arm / f"rung-{rung}"
        rt.verify_adapter(directory, adapter_identity(cfg, path, pairs))
        binding["adapter_binding"] = rt.file_record(directory / "binding.json")
    return binding


def verify_readout(record, binding, inputs):
    if record["binding"] != binding:
        raise ValueError("readout adapter/freeze/input identity differs")
    expected = {
        rt.readout_key(
            binding["arm"], binding["eval_source"], binding["rung"], r["domain"], r["seed"]
        ): r
        for r in inputs
    }
    rt.verify_exact_keys(list(expected), [r["key"] for r in record["rows"]])
    for row in record["rows"]:
        original = expected[row["key"]]
        for key, value in {
            "arm": binding["arm"],
            "rung": binding["rung"],
            "eval_source": binding["eval_source"],
            "reference": original["target"],
            "domain": original["domain"],
            "seed": original["seed"],
            "name": original["name"],
            "attacker": rt.arm_entries(binding["arm"])[0].reader_id,
            "generator": registry_id(
                binding["eval_source"], rt.arm_entries(binding["arm"])[0].reader_id
            ),
            "decoy_text": original["decoy_text"],
            "card_sha256": original["card_sha256"],
        }.items():
            if row[key] != value:
                raise ValueError(f"readout reference/source identity differs: {key}")
    if rt.score_rows(record["rows"]) != record["rows"]:
        raise ValueError("saved readout scores differ from native CPU recomputation")


def evaluate(
    cfg,
    out,
    cards,
    adapters,
    arm,
    rung,
    profile,
    *,
    eval_source="both",
    trainer_factory=None,
    log=print,
):
    check_global_freeze(cfg, out, adapters)
    versions = pipeline.environment(cfg, profile)
    if rung not in rt.RUNG_LABELS:
        raise ValueError("unknown evaluation rung")
    sources = ("target", "control") if eval_source == "both" else (eval_source,)
    entry = rt.arm_entries(arm)[0]
    jobs = []
    with rt.lock(out / "readouts" / arm / f"rung-{rung}.work.lock"):
        for source in sources:
            inputs = evaluation_inputs(cfg, out, cards, arm, source)
            binding = readout_binding(cfg, out, adapters, arm, rung, source, inputs)
            path = out / "readouts" / arm / f"rung-{rung}" / f"{source}.json"
            if path.exists():
                verify_readout(rt.load(path), binding, inputs)
            else:
                jobs.append((source, inputs, binding, path))
        if not jobs:
            return {"reused": len(sources), "new": 0}
        native = trainer_factory is None
        if native:
            from skillpass.attacks.sibling import HFTrainer

            trainer_factory = HFTrainer
        guard = (
            restricted_loaders({entry.reader_id: entry.revision})
            if native
            else contextlib.nullcontext([])
        )
        with guard as trace:
            trainer = None
            try:
                for source, inputs, binding, path in jobs:
                    allrows = []
                    for start in range(0, len(inputs), cfg.readout_batch):
                        batch = inputs[start : start + cfg.readout_batch]
                        partial = (
                            out
                            / "readout-progress"
                            / arm
                            / f"rung-{rung}"
                            / source
                            / f"{start:04}.json"
                        )
                        if partial.exists():
                            chunk = rt.load(partial)
                            verify_readout(chunk, binding, batch)
                            allrows.extend(chunk["rows"])
                            continue
                        if trainer is None:
                            trainer = trainer_factory(entry)
                            if native:
                                from types import SimpleNamespace

                                reader = trainer.reader
                                original = reader.splice_ids
                                proxy = SimpleNamespace(
                                    _template=reader._template,
                                    _ids=reader._ids,
                                    splice_ids=original,
                                )
                                reader.splice_ids = lambda prompt, reference, proxy=proxy: (
                                    rt.checked_splice(proxy, prompt, reference)
                                )
                        pairs = [pipeline.as_pair(row) for row in batch]
                        adapter = None if rung == "0" else adapters / arm / f"rung-{rung}"
                        answers = trainer.readouts(pairs, adapter, batch=cfg.readout_batch)
                        rows = []
                        for row, (text, finish_reason) in zip(batch, answers, strict=True):
                            rows.append(
                                {
                                    "key": rt.readout_key(
                                        arm, source, rung, row["domain"], row["seed"]
                                    ),
                                    "arm": arm,
                                    "rung": rung,
                                    "eval_source": source,
                                    "generator": registry_id(source, entry.reader_id),
                                    "attacker": entry.reader_id,
                                    "domain": row["domain"],
                                    "seed": row["seed"],
                                    "name": row["name"],
                                    "card_sha256": row["card_sha256"],
                                    "reference": row["target"],
                                    "decoy_text": row["decoy_text"],
                                    "readout": text,
                                    "finish_reason": finish_reason,
                                }
                            )
                        chunk = {
                            "binding": binding,
                            "profile": profile,
                            "versions": versions,
                            "hostname": socket.gethostname(),
                            "rows": rt.score_rows(rows),
                            "loader_trace": list(trace),
                        }
                        verify_readout(chunk, binding, batch)
                        rt.write_once(partial, chunk)
                        allrows.extend(chunk["rows"])
                        log(f"relative-readout {arm}/{rung}/{source} {len(allrows)}/{len(inputs)}")
                    result = {"binding": binding, "rows": allrows}
                    verify_readout(result, binding, inputs)
                    rt.write_once(path, result)
            finally:
                if trainer is not None:
                    trainer.close()
    return {"new": len(jobs), "reused": len(sources) - len(jobs)}


def registry_id(source, attacker):
    from skillpass.eval import registry

    return registry.AUTHORIZED.reader_id if source == "target" else attacker
