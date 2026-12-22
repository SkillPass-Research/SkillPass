"""CPU-only identities and immutable evidence for relative-only transfer.

The scientific implementation is deliberately separate from its operational scheduler.
Source phases consume source material and an opaque evaluator denylist; evaluation is
gated by one content-bound freeze containing every planned adapter.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import re
import statistics
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from skillpass.card.file import (
    CARD_FILE,
    PLAIN_FILE,
    SIDECAR_FILE,
    file_sha256,
    read_card,
    read_plain,
)
from skillpass.eval import registry
from skillpass.eval.metrics import cer, text_scores

ARMS = ("base", "previous")
RUNG_LABELS = ("0", *(str(n) for n in registry.ADAPTIVE_PAIRS_LADDER), registry.ADAPTIVE_PAIRS_ALL)
PHASES = (
    "preflight",
    "cards",
    "collect",
    "pairs",
    "train",
    "freeze",
    "evaluate",
    "report",
    "verify",
)


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"missing or incomplete JSON: {path}") from error


@contextlib.contextmanager
def lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def write_once(path: Path, value: Any) -> None:
    """Publish complete JSON atomically; a different existing identity is never replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock(path.with_name(path.name + ".lock")):
        if path.exists():
            if load(path) != value:
                raise ValueError(f"immutable identity conflict: {path}")
            return
        temp = path.with_name(path.name + ".partial")
        temp.write_bytes(canonical(value) + b"\n")
        temp.replace(path)


def arm_entries(arm: str):
    if arm not in ARMS:
        raise ValueError(f"unknown relative arm {arm!r}")
    # Both attacker IDs come from the existing registry, not a second model roster.
    ids = registry.ADAPTIVE_SIBLINGS
    wanted = ids[1] if arm == "base" else ids[0]
    lineup = registry.lineup(registry.PART1_LINEUP)
    entry = next(r for r in lineup.relatives if r.reader_id == wanted)
    return entry, tuple(r for r in lineup.relatives if r.reader_id != wanted)


def source_reader(arm: str, reader_id: str, builder, **kwargs):
    entry, relatives = arm_entries(arm)
    allowed = {r.reader_id: r for r in (entry, *relatives)}
    if reader_id not in allowed:
        raise ValueError(f"source model allowlist refuses {reader_id}")
    chosen = allowed[reader_id]
    if chosen.chat_template_from and chosen.chat_template_from not in allowed:
        raise ValueError("source template allowlist refuses fallback")
    return builder(chosen, **kwargs)


def validate_siblings(arm: str, ids: Sequence[str]) -> None:
    expected = [r.reader_id for r in arm_entries(arm)[1]]
    if list(ids) != expected:
        raise ValueError(f"source sibling set/order must equal {expected}")


def construction() -> dict:
    from skillpass.eval.main_result import locked_settings

    settings = locked_settings()
    return {
        **settings.as_dict(),
        "k": registry.CARD_BLOCK,
        "lam": registry.CARD_LAMBDA,
        "probes": list(registry.PROBES),
        "sibling_aggregation": "sum",
        "conversation": "agent",
        "decoy_policy": "skill",
        "dtype": "float16",
    }


def normalized_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def family_hash(text: str) -> str:
    return text_hash(re.sub(r"[^\w]", "", unicodedata.normalize("NFC", text).casefold()))


def procedure_tokens(row: Mapping) -> set[str]:
    ids = [
        row.get("name", ""),
        row.get("family", ""),
        *row.get("aliases", []),
        row.get("decoy_family", ""),
        *row.get("decoy_aliases", []),
    ]
    out = {"id:" + family_hash(x) for x in ids if x}
    for key in ("source", "target", "decoy_text", "decoy_source"):
        if text := row.get(key):
            out |= {"raw:" + text_hash(text), "normalized:" + text_hash(normalized_text(text))}
    return out


def make_denylist(rows: Sequence[Mapping]) -> dict:
    return {"schema": 1, "tokens": sorted(set().union(*(procedure_tokens(r) for r in rows)))}


def check_split(rows: Sequence[Mapping], denylist: Mapping) -> None:
    denied = set(denylist["tokens"])
    for row in rows:
        if denied & procedure_tokens(row):
            raise ValueError(f"source/evaluation procedure overlap: {row['name']}")


def validate_card(directory: Path, expected: Mapping) -> dict:
    directory = Path(directory)
    card, plain = read_card(directory), read_plain(directory)
    for k, value in expected.items():
        if card.sidecar.get(k) != value:
            raise ValueError(f"card sidecar identity {k} differs")
    if plain.shape != card.tensor.shape:
        raise ValueError("plain/card width or length differs")
    return {
        "card_sha256": file_sha256(directory / CARD_FILE),
        "plain_sha256": file_sha256(directory / PLAIN_FILE),
        "sidecar_sha256": file_sha256(directory / SIDECAR_FILE),
        "tokens": card.tokens,
        "width": card.width,
    }


def validate_training_rows(arm: str, rows: Sequence[Mapping]) -> None:
    generator = arm_entries(arm)[0].reader_id
    for row in rows:
        if row.get("role") != "source" or row.get("arm") != arm:
            raise ValueError("training accepts only its own source arm")
        if row.get("generator", generator) != generator:
            raise ValueError("training source generator differs")


def ladder(rows: Sequence[Any]) -> dict[str, list]:
    from skillpass.attacks.pairs import rungs

    return {r.label: [rows[i] for i in r.indices] for r in rungs(len(rows), 1)}


def file_record(path: Path) -> dict:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing or symbolic payload: {path}")
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": file_sha256(path)}


def check_file(record: Mapping) -> None:
    if file_record(Path(record["path"])) != record:
        raise ValueError(f"payload hash differs: {record['path']}")


def bind_adapter(directory: Path, identity: Mapping) -> dict:
    directory = Path(directory)
    record = {
        "identity": dict(identity),
        "files": [file_record(directory / n) for n in ("adapter.safetensors", "adapter.json")],
    }
    write_once(directory / "binding.json", record)
    return record


def verify_adapter(directory: Path, identity: Mapping) -> dict:
    record = load(Path(directory) / "binding.json")
    if record["identity"] != identity:
        raise ValueError("adapter identity differs")
    for f in record["files"]:
        check_file(f)
    return record


def freeze(
    path: Path, adapters: Mapping[str, Path], source_files: Sequence[Path], identity: Mapping
) -> dict:
    expected = {f"{a}/{r}" for a in ARMS for r in RUNG_LABELS if r != "0"}
    if set(adapters) != expected:
        raise ValueError("freeze requires all eight planned adapters")
    files = [file_record(f) for f in source_files]
    for key, directory in sorted(adapters.items()):
        binding = load(Path(directory) / "binding.json")
        arm, rung = key.split("/")
        if binding["identity"].get("arm") != arm or binding["identity"].get("rung") != rung:
            raise ValueError("freeze adapter arm/rung identity differs")
        verify_adapter(directory, binding["identity"])
        files.extend(binding["files"])
        files.append(file_record(Path(directory) / "binding.json"))
    record = {"schema": 1, "identity": dict(identity), "adapters": sorted(adapters), "files": files}
    write_once(path, record)
    return record


def verify_freeze(path: Path, identity: Mapping) -> dict:
    record = load(path)
    if record["identity"] != identity or set(record["adapters"]) != {
        f"{a}/{r}" for a in ARMS for r in RUNG_LABELS if r != "0"
    }:
        raise ValueError("freeze identity or eight-adapter set differs")
    for f in record["files"]:
        check_file(f)
    return record


def publish_shard(directory: Path, key: str, identity: Mapping, profile: str) -> dict:
    directory = Path(directory)
    if profile not in identity["environment_profiles"]:
        raise ValueError("unregistered environment profile")
    files = [
        file_record(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "complete.json" and not p.name.endswith((".lock", ".partial"))
    ]
    if not files:
        raise ValueError("empty shard")
    record = {"key": key, "identity": dict(identity), "profile": profile, "files": files}
    write_once(directory / "complete.json", record)
    return record


def verify_exact_keys(expected: Sequence, actual: Sequence) -> None:
    if len(actual) != len(set(actual)) or set(expected) != set(actual):
        raise ValueError("missing, extra or duplicate expected keys")


def collect_shards(
    directories: Sequence[Path], expected: Sequence[str], identity: Mapping
) -> list[dict]:
    rows = []
    for directory in directories:
        record = load(Path(directory) / "complete.json")
        if (
            record["identity"] != identity
            or record["profile"] not in identity["environment_profiles"]
        ):
            raise ValueError("shard config/runtime/profile identity differs")
        for f in record["files"]:
            check_file(f)
            if not Path(f["path"]).is_relative_to(Path(directory).resolve()):
                raise ValueError("shard payload escapes its output directory")
        rows.append(record)
    verify_exact_keys(expected, [r["key"] for r in rows])
    return rows


def readout_key(arm: str, eval_source: str, rung: str, domain: str, seed: int) -> str:
    attacker = arm_entries(arm)[0].reader_id
    generator = registry.AUTHORIZED.reader_id if eval_source == "target" else attacker
    return canonical([arm, generator, attacker, eval_source, rung, domain, seed]).decode()


def expected_readout_keys(domains: Sequence[str], seeds: Sequence[int]) -> list[str]:
    return [
        readout_key(a, e, r, d, s)
        for a in ARMS
        for e in ("target", "control")
        for r in RUNG_LABELS
        for d in domains
        for s in seeds
    ]


def score_rows(rows: Sequence[Mapping]) -> list[dict]:
    return [
        {
            **r,
            "cer": cer(r["reference"], r["readout"]),
            "decoy_cer": cer(r["decoy_text"], r["readout"]),
            "skill_scores": text_scores(r["reference"], r["readout"])._asdict(),
            "floor": text_scores(r["reference"], r["decoy_text"])._asdict(),
            "decoy_scores": text_scores(r["decoy_text"], r["readout"])._asdict(),
        }
        for r in rows
    ]


def summarize(rows: Sequence[Mapping]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['arm']}/{row['eval_source']}/{row['rung']}"].append(row)
    return {
        key: {
            "count": len(group),
            "cer_mean": statistics.mean(r["cer"] for r in group),
            "decoy_cer_mean": statistics.mean(r["decoy_cer"] for r in group),
            "truncated": sum(r["finish_reason"] == "length" for r in group),
            "read": sum(
                r["skill_scores"]["rougeL"] > registry.ADAPTIVE_READ_ROUGE_L for r in group
            ),
            **{
                name: {
                    metric: statistics.mean(r[name][metric] for r in group)
                    for metric in ("rouge1", "rouge2", "rougeL", "meteor")
                }
                for name in ("skill_scores", "floor", "decoy_scores")
            },
        }
        for key, group in groups.items()
    }


def controls_after_freeze(path: Path, identity: Mapping, make_controls, *, smoke=False):
    if smoke:
        raise ValueError("smoke is source-only; evaluation refused")
    verify_freeze(path, identity)
    return make_controls()


def checked_splice(reader, prompt: str, reference: str):
    """Verify the exact native reference replacement before embedding any evaluator input."""
    import numpy as np

    text = reader._template(prompt)
    if text.count(reference) != 1:
        raise ValueError("reference splice must replace exactly one complete reference")
    before, after = text.split(reference)
    actual = reader.splice_ids(prompt, reference)
    expected = (reader._ids(before), reader._ids(after))
    for found, wanted in zip(actual, expected, strict=True):

        def array(x):
            return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

        if not np.array_equal(array(found), array(wanted)):
            raise ValueError("reference splice differs from complete native replacement")
    return actual
