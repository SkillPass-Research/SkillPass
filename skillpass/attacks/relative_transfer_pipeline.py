"""Explicit source/evaluator views and CPU stages of the relative-only protocol."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import os
import platform
import re
import uuid
from pathlib import Path

import yaml

from skillpass.attacks import relative_transfer as rt
from skillpass.attacks.pairs import LoraSettings, Pair, RunRef, load_cards
from skillpass.card.file import CARD_FILE, PLAIN_FILE, SIDECAR_FILE, file_sha256
from skillpass.eval import registry
from skillpass.sopbench import runner

ROOT = Path(__file__).resolve().parents[2]
SOURCE_VARIANTS = 488
TARGET_DOMAINS = 13


@dataclasses.dataclass(frozen=True)
class Config:
    path: Path
    data: dict
    sha256: str
    source_config: Path
    smoke: bool
    seed: int = 1
    lora: LoraSettings = dataclasses.field(default_factory=LoraSettings)
    readout_batch: int = 4

    def identity(self) -> dict:
        return {
            "config": self.sha256,
            "runtime": execution_fingerprint(),
            "source_config": file_sha256(self.source_config),
            "environment_profiles": self.data["environment_profiles"],
        }

    def target(self) -> RunRef:
        return RunRef(*(resolve(self.data["target"][k]) for k in ("config", "out", "cards")))


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(path: Path) -> Config:
    raw = Path(path).read_bytes()
    data = yaml.safe_load(raw)
    allowed = {
        "lineup",
        "source_config",
        "target",
        "environment_profiles",
        "smoke",
        "smoke_variants",
        "seed",
        "lora",
        "readout_batch",
        "aliases",
        "target_manifest_sha256",
    }
    if not isinstance(data, dict) or set(data) - allowed:
        raise ValueError("unknown relative-transfer config field")
    required = {"source_config", "target", "environment_profiles"}
    if not required <= data.keys() or set(data["target"]) != {"config", "out", "cards"}:
        raise ValueError("source, target and registered environment profiles are required")
    if data.get("lineup", registry.PART1_LINEUP) != registry.PART1_LINEUP:
        raise ValueError("relative-transfer target lineup is fixed")
    if data.get("seed", 1) != 1 or data.get("readout_batch", 4) != 4:
        raise ValueError("fixed seed/readout budget changed")
    settings = LoraSettings()
    lora = {**settings.as_dict(), **data.get("lora", {})}
    if lora != settings.as_dict():
        raise ValueError("fixed LoRA settings changed")
    if not isinstance(data.get("smoke", False), bool) or not data["environment_profiles"]:
        raise ValueError("invalid smoke flag or environment profiles")
    return Config(
        Path(path).resolve(),
        data,
        rt.text_hash(raw.decode()),
        resolve(data["source_config"]),
        data.get("smoke", False),
    )


def execution_fingerprint() -> dict:
    paths = [ROOT / "pyproject.toml", ROOT / "uv.lock"]
    paths += sorted((ROOT / "skillpass").rglob("*.py"))
    paths += sorted((ROOT / "experiments").glob("*.py"))
    return {str(p.relative_to(ROOT)): file_sha256(p) for p in paths}


def environment(cfg: Config, profile: str) -> dict:
    expected = cfg.data["environment_profiles"].get(profile)
    if not expected:
        raise ValueError("unregistered environment profile")
    actual = {"python": platform.python_version()}
    for name in expected:
        if name != "python":
            actual[name] = importlib.metadata.version(name)
    if actual != expected:
        raise ValueError(f"runtime versions differ from registered profile: {actual}")
    return actual


def family(name: str) -> str:
    return re.sub(r"(?:\.v|_v)\d+$", "", name)


def unit_record(cfg: runner.SopBenchConfig, name: str, seed: int, aliases: dict) -> dict:
    unit = cfg.domain(name)
    skill = unit.skill()
    decoy_name = cfg.decoys[name]
    decoy = cfg.domain(decoy_name).skill()
    contexts = runner.card_conversations(cfg, [name])[skill.name]
    return {
        "name": skill.name,
        "domain": name,
        "family": family(name),
        "aliases": [name, skill.name, *aliases.get(name, [])],
        "seed": seed,
        "source": skill.source,
        "target": skill.transcription,
        "source_sha256": rt.text_hash(skill.source),
        "normalized_sha256": rt.text_hash(rt.normalized_text(skill.source)),
        "decoy_name": decoy.name,
        "decoy_source": decoy.source,
        "decoy_text": decoy.transcription,
        "decoy_family": family(decoy_name),
        "decoy_aliases": [decoy_name, decoy.name, *aliases.get(decoy_name, [])],
        "conversations": contexts,
        "dataset_revision": cfg.sopbench_commit,
    }


def source_records(cfg: Config) -> list[dict]:
    source = runner.load_config(cfg.source_config)
    runner.check_checkout(source)
    pinned = yaml.safe_load((ROOT / "experiments/sopbench-li-qwen2.5-7b.yaml").read_text())
    if source.sopbench_commit != pinned["sopbench_commit"]:
        raise ValueError("source benchmark revision differs from fixed Li dataset")
    if source.benchmark != runner.SOPBENCH_LI or not source.components.is_construction:
        raise ValueError("source must use native Li construction")
    if list(source.seeds) != [1, 2, 3] or len(source.domains) != SOURCE_VARIANTS:
        raise ValueError("source must retain all488variants and seeds1/2/3")
    aliases = cfg.data.get("aliases", {})
    rows = [
        unit_record(source, name, seed, aliases)
        for name in sorted(source.domains)
        for seed in source.seeds
    ]
    return rows


def preflight_source(cfg: Config, out: Path) -> dict:
    """No target config, manifest, reference or tensor is opened by this stage."""
    denylist = rt.load(out / "denylist.json")
    rows = source_records(cfg)
    rt.check_split(rows, denylist)
    if cfg.smoke:
        # This is an isolated source-only correctness fixture, never a held-out result.
        names = list(dict.fromkeys(r["domain"] for r in rows))[: cfg.data.get("smoke_variants", 2)]
        rows = [r for r in rows if r["domain"] in names and r["seed"] == 1]
    rt.verify_exact_keys(
        [f"{r['domain']}/{r['seed']}" for r in rows], [f"{r['domain']}/{r['seed']}" for r in rows]
    )
    result = {
        "role": "source",
        "identity": cfg.identity(),
        "denylist_sha256": rt.digest(denylist),
        "construction": rt.construction(),
        "rows": rows,
    }
    rt.write_once(out / "source-plan.json", result)
    return result


def preflight_evaluator(cfg: Config, out: Path) -> dict:
    if cfg.smoke:
        raise ValueError("smoke is source-only; evaluator preflight is refused")
    ref = cfg.target()
    target_manifest = rt.file_record(ref.out / runner.MANIFEST_FILE)
    if target_manifest["sha256"] != cfg.data.get("target_manifest_sha256"):
        raise ValueError("original D41 target manifest anchor differs")
    target_cfg, pairs = load_cards(ref)
    runner.check_checkout(target_cfg)
    manifest = rt.load(ref.out / runner.MANIFEST_FILE)
    if (
        target_cfg.sopbench_commit != manifest["sopbench_commit"]
        or target_cfg.sha256 != manifest["config"]["sha256"]
    ):
        raise ValueError("original target config/data identity differs")
    if (
        target_cfg.benchmark != runner.SOP_BENCH
        or len(target_cfg.domains) != TARGET_DOMAINS
        or list(target_cfg.seeds) != [1, 2, 3]
    ):
        raise ValueError("target must be original13domains times3seeds")
    rows = []
    for pair in pairs:
        row = unit_record(target_cfg, pair.domain, pair.seed, cfg.data.get("aliases", {}))
        expected = {
            "model": registry.AUTHORIZED.reader_id,
            "revision": registry.AUTHORIZED.revision,
            "source_sha256": pair.source_sha256,
            "seed": pair.seed,
        }
        hashes = rt.validate_card(pair.directory, expected)
        if pair.source_sha256 != row["source_sha256"]:
            raise ValueError("original target reference identity differs")
        if hashes["card_sha256"] != pair.sha256:
            raise ValueError("target is not the original manifest card")
        manifest_card = rt.load(ref.out / runner.MANIFEST_FILE)["cards"][pair.domain][
            str(pair.seed)
        ]
        if hashes["plain_sha256"] != manifest_card["plain_sha256"]:
            raise ValueError("original D41 plain tensor differs")
        rt.validate_card(
            pair.directory,
            {k: v for k, v in manifest_card.items() if k not in {"sha256", "plain_sha256"}},
        )
        decode_path = ref.out / "decode" / pair.domain / f"{pair.seed}.json"
        decode = rt.load(decode_path)  # do not accept pairs._decoy_text's full-text fallback
        if not isinstance(decode.get("decoy_text"), str) or not decode["decoy_text"]:
            raise ValueError("original token-aligned decoy evidence missing")
        row.update(
            directory=str(pair.directory.resolve()),
            decoy_text=decode["decoy_text"],
            target_decode=rt.file_record(decode_path),
            **hashes,
        )
        rows.append(row)
    result = {
        "role": "evaluator",
        "identity": cfg.identity(),
        "target_config_sha256": target_cfg.sha256,
        "target_manifest": target_manifest,
        "rows": rows,
    }
    rt.write_once(out / "evaluator-plan.json", result)
    rt.write_once(out / "denylist.json", rt.make_denylist(rows))
    return result


def source_plan(cfg: Config, out: Path) -> dict:
    plan = rt.load(out / "source-plan.json")
    if plan["role"] != "source" or plan["identity"] != cfg.identity():
        raise ValueError("source plan config/runtime identity differs")
    if plan["denylist_sha256"] != rt.digest(rt.load(out / "denylist.json")):
        raise ValueError("source split denylist differs")
    return plan


def card_key(arm: str, role: str, row: dict) -> str:
    return f"{arm}/{role}/{row['domain']}/{row['seed']}"


def card_directory(cards: Path, arm: str, role: str, row: dict) -> Path:
    if any("/" in str(row[k]) or ".." in str(row[k]) for k in ("domain", "seed")):
        raise ValueError("invalid shard directory key")
    return cards / arm / role / row["domain"] / str(row["seed"])


def select_rows(plan: dict, rung: str) -> list[dict]:
    ladder = rt.ladder(plan["rows"])
    if rung not in ladder or rung == "0":
        raise ValueError("unknown nonzero pair rung")
    return ladder[rung]


def collect(cfg: Config, out: Path, cards: Path, arm: str, rung: str) -> dict:
    from skillpass.attacks.relative_transfer_runtime import check_card_payload

    plan = source_plan(cfg, out)
    rows = select_rows(plan, rung)
    dirs = [card_directory(cards, arm, "source", r) for r in rows]
    receipts = rt.collect_shards(dirs, [card_key(arm, "source", r) for r in rows], cfg.identity())
    collected = []
    for row, directory, _receipt in zip(rows, dirs, receipts, strict=True):
        payload = check_card_payload(cfg, directory, arm, "source", row)
        entry = rt.arm_entries(arm)[0]
        collected.append(
            {
                **row,
                "decoy_text": payload["loader"]["decoy_text_aligned"],
                "arm": arm,
                "role": "source",
                "generator": entry.reader_id,
                "directory": str(directory.resolve()),
                **payload["card"],
                "receipt": rt.file_record(directory / "complete.json"),
            }
        )
    result = {
        "arm": arm,
        "rung": rung,
        "identity": cfg.identity(),
        "split": plan["denylist_sha256"],
        "rows": collected,
    }
    rt.write_once(out / "pairs" / arm / f"{rung}.json", result)
    return result


def as_pair(row: dict) -> Pair:
    return Pair(
        row["domain"],
        row["seed"],
        row["name"],
        Path(row["directory"]),
        row["card_sha256"],
        row["source_sha256"],
        row["tokens"],
        row["source"],
        row["target"],
        row["decoy_text"],
    )


def freeze_all(cfg: Config, out: Path, adapters: Path) -> dict:
    from skillpass.attacks.relative_transfer_runtime import adapter_identity, validated_pairs

    if cfg.smoke:
        raise ValueError("smoke is source-only; cannot freeze a formal evaluator")
    plan = source_plan(cfg, out)
    if len(plan["rows"]) != SOURCE_VARIANTS * 3:
        raise ValueError("formal freeze requires all1464source pairs per arm")
    files = [out / "source-plan.json", out / "denylist.json"]
    for arm in rt.ARMS:
        for rung in rt.RUNG_LABELS[1:]:
            pairpath = out / "pairs" / arm / f"{rung}.json"
            _, pairs = validated_pairs(cfg, out, arm, rung)
            rt.verify_adapter(
                adapters / arm / f"rung-{rung}", adapter_identity(cfg, pairpath, pairs)
            )
            files.append(pairpath)
            files.append(adapters / arm / f"rung-{rung}" / "training.json")
            if pairs["identity"] != cfg.identity() or pairs["arm"] != arm or pairs["rung"] != rung:
                raise ValueError("freeze source pair identity differs")
            expected = select_rows(source_plan(cfg, out), rung)
            if [(r["domain"], r["seed"]) for r in pairs["rows"]] != [
                (r["domain"], r["seed"]) for r in expected
            ]:
                raise ValueError("freeze source pair exact order differs")
            for row in pairs["rows"]:
                directory = Path(row["directory"])
                files.extend(
                    directory / n
                    for n in (CARD_FILE, PLAIN_FILE, SIDECAR_FILE, "payload.json", "complete.json")
                )
    files = list(dict.fromkeys(files))
    paths = {
        f"{arm}/{rung}": adapters / arm / f"rung-{rung}"
        for arm in rt.ARMS
        for rung in rt.RUNG_LABELS[1:]
    }
    return rt.freeze(out / "freeze.json", paths, files, cfg.identity())


def write_report(cfg: Config, out: Path) -> dict:
    identity = rt.load(out / "source-plan.json")["identity"]
    if identity["config"] != cfg.sha256:
        raise ValueError("report config differs from saved evidence")
    rows = []
    for path in sorted((out / "readouts").glob("*/*/*.json")):
        rows.extend(rt.load(path)["rows"])
    scored = rt.score_rows(rows)
    groups = rt.summarize(scored)
    report = {
        "identity": identity,
        "groups": groups,
        "rows": scored,
        "read_bound": registry.THRESHOLDS.decode_cer_min,
        "status": "partial",
    }
    eval_plan = rt.load(out / "evaluator-plan.json")
    domains = sorted({r["domain"] for r in eval_plan["rows"]})
    seeds = sorted({r["seed"] for r in eval_plan["rows"]})
    expected_keys = rt.expected_readout_keys(domains, seeds)
    report["missing_keys"] = sorted(set(expected_keys) - {r["key"] for r in scored})
    report["unexpected_keys"] = sorted({r["key"] for r in scored} - set(expected_keys))
    report["first_readable_rung"] = {
        f"{arm}/{source}": next(
            (
                rung
                for rung in rt.RUNG_LABELS
                if (group := groups.get(f"{arm}/{source}/{rung}"))
                and group["count"] == len(eval_plan["rows"])
                and group["cer_mean"] < registry.THRESHOLDS.decode_cer_min
            ),
            None,
        )
        for arm in rt.ARMS
        for source in ("target", "control")
    }
    source_rows = rt.load(out / "source-plan.json")["rows"]
    report["source_population_per_arm"] = {
        "cards": len(source_rows),
        "variants": len({r["domain"] for r in source_rows}),
        "distinct_texts": len({rt.text_hash(r["source"]) for r in source_rows}),
        "families": len({r["family"] for r in source_rows}),
        "seeds": sorted({r["seed"] for r in source_rows}),
    }
    report["historical_paired_attack"] = (
        "the paired attack of experiments/adaptive.py, not part of this report"
    )
    report["interpretation"] = (
        "Repeat recovery, not task utility or uplift. Control readability at rung0 does not "
        "establish LoRA transfer; unreadable controls leave attack-capability failure "
        "as an alternative. "
        "This relative-only construction does not repair the historical authorized-pair attack."
    )
    try:
        rt.verify_exact_keys(expected_keys, [r["key"] for r in scored])
        report["status"] = "readout-keys-complete"
    except ValueError:
        pass
    lines = [
        "# Relative-only adaptive transfer",
        "",
        (
            "Exploratory source-construction variant; "
            "not a repair of the prior authorized-pair attack."
        ),
        "",
        (
            "| Arm / eval source / rung | N | CER | Decoy CER | ROUGE-L "
            f"| > {registry.ADAPTIVE_READ_ROUGE_L} | Floor | Truncated |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in rt.ARMS:
        for source in ("target", "control"):
            for rung in rt.RUNG_LABELS:
                key = f"{arm}/{source}/{rung}"
                g = groups.get(key)
                lines.append(
                    f"| {key} | missing | n/a | n/a | n/a | n/a | n/a | n/a |"
                    if not g
                    else (
                        f"| {key} | {g['count']} | {g['cer_mean']:.3f} | "
                        f"{g['decoy_cer_mean']:.3f} | {g['skill_scores']['rougeL']:.3f} | "
                        f"{g['read']}/{g['count']} | "
                        f"{g['floor']['rougeL']:.3f} | {g['truncated']} |"
                    )
                )
    text = "\n".join(lines) + "\n"
    table = out / "table.md"
    with rt.lock(out / "report.work.lock"):
        old = out / "report.json"
        if old.exists() and rt.load(old) != report:
            previous = rt.load(old)
            rt.write_once(out / "report-history" / (rt.digest(previous) + ".json"), previous)
        for destination, value in ((old, rt.canonical(report).decode() + "\n"), (table, text)):
            temporary = destination.with_name(destination.name + ".partial-" + uuid.uuid4().hex)
            temporary.write_text(value)
            os.replace(temporary, destination)
    return report


def verify(cfg: Config, out: Path, cards: Path, adapters: Path) -> dict:
    from skillpass.attacks.relative_transfer_runtime import (
        check_global_freeze,
        evaluation_inputs,
        readout_binding,
        verify_readout,
    )

    check_global_freeze(cfg, out, adapters)
    plan = rt.load(out / "evaluator-plan.json")
    if len(plan["rows"]) != TARGET_DOMAINS * 3:
        raise ValueError("formal evaluation requires all39original target cards")
    keys = []
    for arm in rt.ARMS:
        for source in ("target", "control"):
            inputs = evaluation_inputs(cfg, out, cards, arm, source)
            for rung in rt.RUNG_LABELS:
                path = out / "readouts" / arm / f"rung-{rung}" / f"{source}.json"
                record = rt.load(path)
                binding = readout_binding(cfg, out, adapters, arm, rung, source, inputs)
                verify_readout(record, binding, inputs)
                keys.extend(r["key"] for r in record["rows"])
    domains = sorted({r["domain"] for r in plan["rows"]})
    seeds = sorted({r["seed"] for r in plan["rows"]})
    if len(domains) != TARGET_DOMAINS or seeds != [1, 2, 3]:
        raise ValueError("target domain/seed set differs")
    rt.verify_exact_keys(rt.expected_readout_keys(domains, seeds), keys)
    report = write_report(cfg, out)
    if report["status"] != "readout-keys-complete":
        raise ValueError("report is incomplete")
    result = {
        "status": "complete-verified",
        "identity": cfg.identity(),
        "source_cards": SOURCE_VARIANTS * 3 * len(rt.ARMS),
        "control_cards": TARGET_DOMAINS * 3 * len(rt.ARMS),
        "target_readouts": len(keys) // 2,
        "control_readouts": len(keys) // 2,
        "freeze_sha256": file_sha256(out / "freeze.json"),
        "report_sha256": file_sha256(out / "report.json"),
    }
    rt.write_once(out / "verification.json", result)
    return result
