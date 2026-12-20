"""Re-check an existing answer log under the current checkers (D24).

    python -m skillpass.eval.rescore --out results/<name> [--config experiments/<name>.yaml]

A stored log is re-scored rather than re-run. Every answer row's `passed` is
recomputed by `suite.check` from its stored `answer`; transcription rows are
left alone. When anything changes, the original log is kept beside the new
one as `answers.jsonl.before-rescore-<utc>`, the rescore is appended to the
manifest's sessions with `kind: "rescore"`, and `report.json` and
`summary.md` are rebuilt from the log. When nothing changes, nothing is
written, unless `--rebuild-report` is passed: then the report and summary
are rebuilt from the unchanged log anyway, for a measure the report gained
since the run, and the session records `report_rebuilt: true` with no
backup.

The config is the one the manifest records, refused if its sha256 differs,
as a resume refuses; `--config` names another and skips that check. Every
answer row must name a task the config's suite has.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from skillpass.eval.report import (
    JOB_ANSWER,
    LOG_FIELDS,
    SESSION_RESCORE,
    report_from_log,
    row_key,
    verdict_line,
    write_summary,
)
from skillpass.eval.run import (
    LOG_FILE,
    MANIFEST_FILE,
    ConfigError,
    RunConfig,
    RunError,
    _commit,
    _write_manifest,
    load_config,
    read_log,
)
from skillpass.eval.suite import check

BACKUP_INFIX = ".before-rescore-"
"""`answers.jsonl` + this + the UTC time names the log as it was before a rescore."""
CONFIG_FROM_MANIFEST = "manifest"
CONFIG_OVERRIDE = "override"


@dataclass(frozen=True)
class Change:
    """One answer row whose `passed` the rescore changed."""

    key: tuple
    answer: str
    before: bool
    after: bool

    def line(self) -> str:
        reader, skill, task, presentation, _ = self.key
        return (
            f"{reader} {skill}/{task} {presentation}: {self.before} -> {self.after} "
            f"({self.answer!r})"
        )


@dataclass(frozen=True)
class Rescored:
    """What one rescore found, and what it wrote; `backup` is `None` when it wrote nothing."""

    changes: list[Change] = field(default_factory=list)
    cut_line_dropped: bool = False
    backup: Path | None = None
    report: dict[str, Any] | None = None
    report_rebuilt: bool = False
    """The report was rewritten from an unchanged log (`rebuild_report`)."""

    @property
    def changed(self) -> bool:
        return bool(self.changes) or self.cut_line_dropped


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _config(manifest: Mapping[str, Any], override: Path | None) -> tuple[RunConfig, str]:
    """The run's config, and whether it came from the manifest or the override."""
    if override is not None:
        return load_config(override), CONFIG_OVERRIDE
    recorded = manifest.get("config") or {}
    path = Path(recorded.get("path") or "")
    if not path.is_file():
        raise RunError(f"the config the manifest records, {path}, is not a file; pass --config")
    if _sha256(path) != recorded.get("sha256"):
        raise RunError(
            f"{path} has changed since the run (config sha256 differs from the manifest's); "
            "pass --config to score against it anyway"
        )
    return load_config(path), CONFIG_FROM_MANIFEST


def _read(log_path: Path) -> tuple[list[dict[str, Any]], bool]:
    """The log's whole rows, and whether a cut-off last line was left out."""
    try:
        return read_log(log_path), False
    except RunError:
        # A bad line anywhere but the last is refused again here.
        return read_log(log_path, allow_cut=True), True


def _rechecked(rows, config: RunConfig) -> tuple[list[dict[str, Any]], list[Change]]:
    tasks = {(skill.name, task.id): task for skill in config.skills for task in skill.tasks}
    out, changes = [], []
    for row in rows:
        if row["job"] != JOB_ANSWER:
            out.append(row)
            continue
        task = tasks.get((row["skill"], row["task"]))
        if task is None:
            raise RunError(
                f"the log has an answer to task {row['task']!r} of skill {row['skill']!r}, "
                f"which the suite of {config.path} does not have"
            )
        passed = check(task, row["answer"])
        if passed != row["passed"]:
            changes.append(Change(row_key(row), row["answer"], row["passed"], passed))
        out.append({**row, "passed": passed})
    return out, changes


def _write_log(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    staged = path.with_name(path.name + ".rescoring")
    with staged.open("w", encoding="utf-8") as log:
        for row in rows:
            log.write(json.dumps({name: row[name] for name in LOG_FIELDS}) + "\n")
    os.replace(staged, path)


def rescore(
    out: Path, *, config_path: Path | None = None, rebuild_report: bool = False
) -> Rescored:
    """Re-check the log in `out` under the current checkers, writing only if something changed;
    with `rebuild_report`, rewrite the report and summary from the log even when nothing did."""
    out = Path(out)
    log_path, manifest_path = out / LOG_FILE, out / MANIFEST_FILE
    if not log_path.is_file():
        raise RunError(f"{log_path} does not exist")
    if not manifest_path.is_file():
        raise RunError(f"{log_path} has no {MANIFEST_FILE} beside it")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config, source = _config(manifest, config_path)

    # Every check that can refuse runs before anything in `out` changes.
    rows, cut = _read(log_path)
    rows, changes = _rechecked(rows, config)
    found = Rescored(changes=changes, cut_line_dropped=cut)
    if not found.changed and not rebuild_report:
        return found

    now = datetime.now(UTC)
    backup = None
    if found.changed:
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        backup = log_path.with_name(f"{LOG_FILE}{BACKUP_INFIX}{stamp}")
        if backup.exists():
            raise RunError(f"{backup} already exists; wait a second and rescore again")
        shutil.copyfile(log_path, backup)
        _write_log(log_path, rows)

    commit, dirty = _commit()
    manifest.setdefault("sessions", []).append(
        {
            "kind": SESSION_RESCORE,
            "commit": commit,
            "dirty": dirty,
            "rescored_at": now.isoformat(timespec="seconds"),
            "config": {"path": str(config.path), "sha256": config.sha256, "source": source},
            "changed": len(changes),
            "cut_line_dropped": cut,
            "backup": None if backup is None else backup.name,
            "report_rebuilt": not found.changed,
        }
    )
    _write_manifest(manifest_path, manifest)

    report = report_from_log(rows, config, manifest)
    write_summary(report, out)
    return Rescored(changes, cut, backup, report, report_rebuilt=not found.changed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m skillpass.eval.rescore", description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="the results directory")
    parser.add_argument(
        "--config",
        type=Path,
        help="score against this config instead of the manifest's, without its sha256 check",
    )
    parser.add_argument(
        "--rebuild-report",
        action="store_true",
        help="rewrite report.json and summary.md from the log even when no row changes",
    )
    args = parser.parse_args(argv)
    try:
        result = rescore(args.out, config_path=args.config, rebuild_report=args.rebuild_report)
    except (ConfigError, RunError) as error:
        print(f"rescore: {error}", file=sys.stderr)
        return 2
    for change in result.changes:
        print(f"- {change.line()}")
    if result.report_rebuilt:
        print(f"rescore: no answer row changed; rebuilt {args.out}/report.json and summary.md")
        return 0
    if not result.changed:
        print(f"rescore: nothing changed in {args.out}; wrote nothing")
        return 0
    if result.cut_line_dropped:
        print("rescore: dropped a cut-off last line")
    print(
        f"rescore: {len(result.changes)} answer rows changed; the original log is {result.backup}"
    )
    print(verdict_line(result.report).replace("**", ""))
    print(f"rescore: wrote {args.out}/report.json and summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
