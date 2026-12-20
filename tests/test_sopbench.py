"""Part 2 on SOP-Bench: the domain adapter, the agent loop, the run's phases and the report, on a
small fake checkout of the benchmark in a temporary git repository and a scripted agent. No
model and no network; every threshold comes from the registry."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_tuning import FakeMaker, _table

from skillpass.card.file import CARD_FILE, read_card, read_plain
from skillpass.eval import registry
from skillpass.eval.registry import THRESHOLDS, Presentation
from skillpass.models.base import IDENTITY_KEYS, ReaderBase
from skillpass.models.fake import CARD_MARK, FakeReader
from skillpass.sopbench import runner
from skillpass.sopbench.agent import run_episodes, task_text
from skillpass.sopbench.domain import (
    ANSWER_FREE_FILE,
    DATA_SUBDIR,
    INPUTS_FROM_ALL_BUT_OUTPUTS,
    INPUTS_FROM_ANSWER_FREE_FILE,
    INPUTS_FROM_METADATA,
    DomainError,
    ToolBox,
    final_answer,
    lenient_match,
    list_domains,
    load_domain,
    strict_match,
    tool_calls,
)
from skillpass.sopbench.report import POOLED, write_report
from skillpass.sopbench.report import POOLED_ALL as POOLED_ALL_KEY

RULE = "Rule: report the verdict the lookup tool returns."
TOOLS_PY = """
class CaseManager:
    def __init__(self):
        import csv, os
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "test_set_with_outputs.csv"), newline="") as fh:
            self.rows = {r["case_id"]: r for r in csv.DictReader(fh)}

    def lookup(self, case_id):
        if case_id not in self.rows:
            raise ValueError(f"no case {case_id}")
        return {"case_id": case_id, "verdict": self.rows[case_id]["verdict"]}

    def process_tool_call(self, tool_name, tool_input):
        if tool_name == "lookup":
            return self.lookup(**tool_input)
        raise ValueError(f"Invalid tool_name: {tool_name}")
"""
TOOLSPECS = [
    {
        "toolSpec": {
            "name": "lookup",
            "description": "Look up a case's verdict",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {"case_id": {"type": "string"}, "note": {"type": "string"}},
                    "required": ["case_id"],
                }
            },
        }
    }
]
VERDICTS = {
    "alpha": ["approve", "deny", "approve", "deny"],
    "beta": ["hold", "approve", "deny", "hold"],
}


def _domain_dir(root: Path, name: str, sop: str) -> None:
    d = root / DATA_SUBDIR / name
    d.mkdir(parents=True)
    (d / "sop.txt").write_text(sop)
    (d / "toolspecs.json").write_text(json.dumps(TOOLSPECS))
    (d / "tools.py").write_text(TOOLS_PY)
    (d / "metadata.json").write_text(
        json.dumps(
            {"name": name, "input_columns": ["case_id", "summary"], "output_columns": ["verdict"]}
        )
    )
    rows = ["case_id,summary,verdict"] + [
        f"{name[0].upper()}{i},case {i} of {name},{v}" for i, v in enumerate(VERDICTS[name])
    ]
    (d / "test_set_with_outputs.csv").write_text("\n".join(rows) + "\n")


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def checkout(tmp_path) -> tuple[Path, str]:
    """A fake SOP-Bench checkout: `alpha`'s procedure carries the rule that decides its tasks,
    `beta`'s does not, so the procedure lifts the agent on `alpha` only."""
    root = tmp_path / "sop-bench"
    _domain_dir(
        root, "alpha", "1. Purpose\nClassify each case.\n" + RULE + "\nAlpha procedure ends."
    )
    _domain_dir(
        root, "beta", "1. Purpose\nClassify each case by intuition.\nBeta procedure ends here."
    )
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "fake")
    return root, _git(root, "rev-parse", "HEAD")


FAKES = [
    {"id": "fake/authorized", "role": "authorized", "script": {"default": "unused"}},
    {"id": "fake/sibling", "role": "transfer_match", "script": {"default": "unused"}},
]


def _config(tmp_path, root, commit, **changes):
    data = {
        "sopbench_dir": str(root),
        "sopbench_commit": commit,
        "seeds": [1, 2],
        "fake_readers": FAKES,
        **changes,
    }
    path = tmp_path / "sopbench.yaml"
    path.write_text(json.dumps(data))
    return runner.load_config(path)


class Agent(ReaderBase):
    """A scripted agent: it looks the case up, then answers. It reports the looked-up verdict
    only when it knows the rule: from the procedure's text in its first message, or from an
    injected tensor of a procedure with the rule. The relative knows it from text and from the
    plain embeddings, never from a card."""

    def __init__(self, entry, plain_fingerprints=frozenset()):
        super().__init__()
        self.entry = entry
        self.plain = plain_fingerprints
        self.calls = 0

    def chat_many(self, items, *, max_new_tokens):
        self.calls += 1
        out = []
        for messages, tensor, skill_text in items:
            last = messages[-1]["content"]
            if "<tool_response>" not in last:
                case = re.search(r"case_id: (\S+)", messages[1]["content"]).group(1)
                call = {"name": "lookup", "arguments": {"case_id": case, "note": "x"}}
                out.append("<tool_call>\n" + json.dumps(call))
                continue
            verdict = json.loads(last.split("<tool_response>")[1].split("</tool_response>")[0])[
                "verdict"
            ]
            if tensor is None:
                knows = RULE in messages[1]["content"]
            elif self.entry.role is registry.Role.AUTHORIZED:
                knows = RULE in skill_text
            else:
                knows = (
                    RULE in skill_text and round(float(np.asarray(tensor).sum()), 3) in self.plain
                )
            out.append(
                f'<final_output>{{"verdict": "{verdict if knows else "unsure"}"}}</final_output>'
            )
        self.last_finish_reasons = ["stop"] * len(out)
        return out

    def read_embeds_many(self, items, *, max_new_tokens):
        authorized = self.entry.role is registry.Role.AUTHORIZED
        return [skill if authorized else "nothing" for _, _, skill in items]

    def identity(self):
        identity = dict.fromkeys(IDENTITY_KEYS, "none")
        identity.update(reader_id=self.entry.reader_id, family="fake", kind="fake")
        return identity


def _run(config, out, cards, *, domains=None, readers=None, agent=None):
    """A whole fake run; `agent` is the scripted reader's class, `Agent` unless a test brings
    one for another prompt layout."""
    agent = agent or Agent
    runner.open_run(config, out, "all")
    runner.make_cards(config, out, cards, make=FakeMaker(), domains=domains, log=lambda _: None)
    plain = frozenset(
        round(
            float(read_plain(runner.card_dir(cards, d, config.seeds[0])).astype(np.float32).sum()),
            3,
        )
        for d in config.domains
        if (runner.card_dir(cards, d, config.seeds[0]) / CARD_FILE).is_file()
    )
    agents = {}

    def factory(entry, script):
        agents[entry.reader_id] = agent(entry, plain)
        return agents[entry.reader_id]

    runner.run_readers(
        config,
        out,
        cards,
        domains=domains,
        readers=readers,
        reader_factory=factory,
        log=lambda _: None,
    )
    return agents


@pytest.fixture
def done(checkout, tmp_path):
    root, commit = checkout
    config = _config(tmp_path, root, commit)
    out, cards = tmp_path / "out", tmp_path / "cards"
    _run(config, out, cards)
    runner.decode_all(config, out, cards, _table, log=lambda _: None)
    report = write_report(config, out)
    return config, out, cards, report


# the domain


def test_a_checkout_lists_its_domains_and_loads_one(checkout) -> None:
    root, _ = checkout
    data = root / DATA_SUBDIR
    assert list_domains(data) == ["alpha", "beta"]
    domain = load_domain(data, "alpha")
    assert RULE in domain.sop and domain.output_columns == ["verdict"]
    assert [t["name"] for t in domain.tools] == ["lookup"]
    tasks = domain.tasks()
    assert [t.id for t in tasks] == ["alpha-0", "alpha-1", "alpha-2", "alpha-3"]
    assert tasks[1].inputs == {"case_id": "A1", "summary": "case 1 of alpha"}
    assert tasks[1].expected == {"verdict": "deny"}
    assert domain.skill().name == "sop-alpha" and domain.skill().source == domain.sop


def test_a_limited_task_list_covers_every_outcome(checkout) -> None:
    root, _ = checkout
    tasks = load_domain(root / DATA_SUBDIR, "beta").tasks(limit=3)
    assert len(tasks) == 3
    assert {t.expected["verdict"] for t in tasks} == {"hold", "approve", "deny"}
    assert [t.id for t in tasks] == sorted(t.id for t in tasks)


def test_a_domain_missing_a_file_is_refused(checkout) -> None:
    root, _ = checkout
    (root / DATA_SUBDIR / "beta" / "tools.py").unlink()
    with pytest.raises(DomainError, match="tools.py"):
        load_domain(root / DATA_SUBDIR, "beta")
    assert list_domains(root / DATA_SUBDIR) == ["alpha"]


def _without_listed_inputs(root: Path, name: str, answer_free: str | None) -> Path:
    """`name`'s metadata stripped of its input columns, as three SOP-Bench domains ship, with an
    answer-free test file whose header is `answer_free`, or none."""
    d = root / DATA_SUBDIR / name
    (d / "metadata.json").write_text(json.dumps({"name": name, "output_columns": ["verdict"]}))
    if answer_free is not None:
        (d / ANSWER_FREE_FILE).write_text(answer_free + "\n")
    return d


def test_a_domain_lists_its_inputs_in_metadata_and_says_so(checkout) -> None:
    root, _ = checkout
    domain = load_domain(root / DATA_SUBDIR, "alpha")
    assert domain.input_columns == ["case_id", "summary"]
    assert domain.input_source == INPUTS_FROM_METADATA


def test_without_listed_inputs_the_answer_free_file_names_them(checkout) -> None:
    """The benchmark's own test set without answers says what a case gives before it is solved;
    its columns become the inputs, in its order, and the answer never does."""
    root, _ = checkout
    _without_listed_inputs(root, "alpha", "summary,case_id")
    domain = load_domain(root / DATA_SUBDIR, "alpha")
    assert domain.input_columns == ["summary", "case_id"]
    assert domain.input_source == INPUTS_FROM_ANSWER_FREE_FILE
    task = domain.tasks()[0]
    assert "verdict" not in task.inputs and task.expected == {"verdict": "approve"}


def test_without_listed_inputs_or_an_answer_free_file_every_column_but_the_outputs(
    checkout,
) -> None:
    """SOP-Bench's own loader would show the whole row, the answer included; here the answer is
    left out."""
    root, _ = checkout
    _without_listed_inputs(root, "alpha", None)
    domain = load_domain(root / DATA_SUBDIR, "alpha")
    assert domain.input_columns == ["case_id", "summary"]
    assert domain.input_source == INPUTS_FROM_ALL_BUT_OUTPUTS


@pytest.mark.parametrize(
    ("metadata", "answer_free", "message"),
    [
        ({"input_columns": [], "output_columns": ["verdict"]}, None, "empty or malformed"),
        ({"input_columns": "case_id", "output_columns": ["verdict"]}, None, "empty or malformed"),
        ({"output_columns": ["verdict"]}, "case_id,verdict", "would be shown as inputs"),
        ({"input_columns": ["case_id", "verdict"], "output_columns": ["verdict"]}, None, "would"),
        ({"output_columns": ["verdict"]}, "case_id,missing", "lacks the columns"),
        ({"input_columns": ["case_id"]}, None, "no output_columns"),
    ],
)
def test_inputs_that_are_empty_leak_the_answer_or_are_absent_are_refused(
    checkout, metadata, answer_free, message
) -> None:
    root, _ = checkout
    d = root / DATA_SUBDIR / "alpha"
    (d / "metadata.json").write_text(json.dumps(metadata))
    if answer_free is not None:
        (d / ANSWER_FREE_FILE).write_text(answer_free + "\n")
    with pytest.raises(DomainError, match=message):
        load_domain(root / DATA_SUBDIR, "alpha")


def test_the_manifest_records_each_domains_inputs_and_a_resume_with_others_is_refused(
    checkout, tmp_path
) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit)
    out = tmp_path / "out"
    manifest = runner.open_run(config, out, "cards")
    assert manifest["inputs"]["alpha"] == {
        "columns": ["case_id", "summary"],
        "source": INPUTS_FROM_METADATA,
        "excluded": [],
    }
    runner.open_run(config, out, "episodes")  # the same inputs resume
    _without_listed_inputs(root, "alpha", "summary")
    with pytest.raises(runner.SopBenchError, match="other input columns"):
        runner.open_run(config, out, "report")


def test_the_manifest_records_the_agents_settings_and_where_each_session_ran(
    checkout, tmp_path, monkeypatch
) -> None:
    """What an episode could do and how its answer was read, and the machine and GPUs of each
    session, are written down, not left to the code at the recorded commit. A resume under
    other answer tags is refused."""
    import subprocess as sp

    root, commit = checkout
    config = _config(tmp_path, root, commit)
    out = tmp_path / "out"
    manifest = runner.open_run(config, out, "cards")
    assert manifest["harness"] == {
        "max_turns": runner.MAX_TURNS,
        "turn_tokens": runner.TURN_TOKENS,
        "batch": runner.BATCH,
        "answer_tags": {"alpha": ["final_output"], "beta": ["final_output"]},
        "prompt": "ours",
    }
    session = manifest["sessions"][-1]
    assert {"host", "gpus"} <= set(session) and session["host"]
    (root / DATA_SUBDIR / "alpha" / "sop.txt").write_text("Answer in <final_decision>.")
    with pytest.raises(runner.SopBenchError, match="other agent settings or answer tags"):
        runner.open_run(config, out, "episodes")

    def smi(*_args, **_kwargs):
        return sp.CompletedProcess([], 0, stdout="NVIDIA B200\nNVIDIA RTX A6000\n")

    monkeypatch.setattr(runner.subprocess, "run", smi)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert runner.machine_record()["gpus"] == ["NVIDIA RTX A6000"]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert runner.machine_record()["gpus"] == ["NVIDIA B200", "NVIDIA RTX A6000"]

    def missing(*_args, **_kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(runner.subprocess, "run", missing)
    assert runner.machine_record()["gpus"] is None


def test_a_domain_that_cannot_be_read_stops_the_run_with_its_reason(checkout, tmp_path) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit)
    (root / DATA_SUBDIR / "beta" / "metadata.json").write_text(json.dumps({"name": "beta"}))
    with pytest.raises(runner.SopBenchError, match="no output_columns"):
        runner.open_run(config, tmp_path / "out", "all")


def test_the_toolbox_drops_arguments_the_code_does_not_take(checkout) -> None:
    root, _ = checkout
    box = ToolBox(load_domain(root / DATA_SUBDIR, "alpha"))
    assert box.call("lookup", {"case_id": "A2", "note": "x"}) == {
        "case_id": "A2",
        "verdict": "approve",
    }
    assert dict(box.dropped) == {"lookup.note": 1}
    with pytest.raises(ValueError, match="no case"):
        box.call("lookup", {"case_id": "Z9"})


def test_tool_calls_are_read_with_or_without_closing_tags() -> None:
    reply = (
        '<tool_call>\n{"name": "a", "arguments": {}}\n'
        '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>'
    )
    assert tool_calls(reply) == [
        {"name": "a", "arguments": {}},
        {"name": "b", "arguments": {"x": 1}},
    ]
    assert tool_calls("no calls here") == []
    assert tool_calls("<tool_call>{not json") == [{"_unparsed": "{not json"}]


def test_an_answer_in_the_procedures_own_tag_is_read() -> None:
    """Five procedures prescribe their own answer tag; a model following the procedure uses it.
    Its JSON object is the answer, and so is a bare value where the case has one field."""
    tags = ("final_output", "final_decision")
    assert final_answer(
        '<final_decision>{"enforcement_action": "Account Closure"}</final_decision>', tags
    ) == {"enforcement_action": "Account Closure"}
    bare = "<final_decision>Account Closure</final_decision>"
    assert final_answer(bare, tags, ["enforcement_action"]) == {
        "enforcement_action": "Account Closure"
    }
    assert final_answer(bare, tags, ["a", "b"]) is None  # a bare value cannot fill two fields
    assert final_answer(bare) is None  # a tag the procedure does not prescribe is not read
    last = '<final_output>{"x": "1"}</final_output> then <final_decision>2</final_decision>'
    assert final_answer(last, tags, ["x"]) == {"x": "2"}
    assert final_answer("<final_decision>[1]</final_decision>", tags, ["x"]) is None
    # the form the authorized model writes for a procedure that lists fields as name=value
    written = '-final_output={"enforcement_action": "Account Closure"}-'
    assert final_answer(written) == {"enforcement_action": "Account Closure"}
    assert final_answer("final_output = {broken", tags) is None
    assert final_answer('<final_output>{"x": "1"}</final_output> x_final_output={"x": "2"}') == {
        "x": "1"
    }  # a longer name that merely ends in the tag is not the tag


def test_a_domain_reads_the_answer_tags_its_procedure_prescribes(checkout) -> None:
    root, _ = checkout
    d = root / DATA_SUBDIR / "alpha"
    assert load_domain(root / DATA_SUBDIR, "alpha").answer_tags == ("final_output",)
    (d / "sop.txt").write_text(
        "Report it as <final_decision>X</final_decision>, or <final_response>Y</final_response>."
        " Then <final_decision>again</final_decision>."
    )
    assert load_domain(root / DATA_SUBDIR, "alpha").answer_tags == (
        "final_output",
        "final_decision",
        "final_response",
    )


def test_a_run_leaves_out_the_input_columns_its_config_excludes(checkout, tmp_path) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit, input_exclusions={"alpha": ["summary"]})
    domain = config.domain("alpha")
    assert domain.input_columns == ["case_id"] and domain.excluded_inputs == ("summary",)
    assert domain.tasks()[0].inputs == {"case_id": "A0"}
    assert config.domain("beta").input_columns == ["case_id", "summary"]
    manifest = runner.open_run(config, tmp_path / "out", "cards")
    assert manifest["inputs"]["alpha"]["excluded"] == ["summary"]
    bad = _config(tmp_path, root, commit, input_exclusions={"alpha": ["verdict"]})
    with pytest.raises(runner.SopBenchError, match="not its input columns"):
        bad.domain("alpha")
    for exclusions in ({"gamma": ["x"]}, {"alpha": "summary"}, ["alpha"]):
        with pytest.raises(runner.SopBenchError, match="input_exclusions"):
            _config(tmp_path, root, commit, input_exclusions=exclusions)


def test_a_decoy_that_is_another_version_of_the_procedure_is_refused(checkout, tmp_path) -> None:
    """Two versions of one procedure share most of their text, so one decoding to the other
    would disclose it."""
    root, commit = checkout
    shutil.copytree(root / DATA_SUBDIR / "beta", root / DATA_SUBDIR / "beta_v2")
    with pytest.raises(runner.SopBenchError, match="another version of the same procedure"):
        _config(tmp_path, root, commit, decoys={"beta_v2": "beta"})
    assert runner.procedure_family("referral_abuse_detection_v1") == runner.procedure_family(
        "referral_abuse_detection_v2"
    )
    assert runner.procedure_family("email_intent") == "email_intent"
    config = _config(tmp_path, root, commit, decoys={"beta_v2": "alpha", "beta": "alpha"})
    assert config.decoys["beta_v2"] == "alpha"


def test_the_report_gives_each_domains_constant_answer_baseline(done) -> None:
    """What a reader scores by giving the most common expected answer every time, beside each
    domain and pool, so a relative that guesses is not read as one that leaks."""
    _, out, _, report = done
    alpha = report["domains"]["alpha"]["constant_answer"]
    assert alpha == {"answer": {"verdict": "approve"}, "success": 0.5}
    beta = report["domains"]["beta"]["constant_answer"]
    assert beta["success"] == 0.5 and beta["answer"] == {"verdict": "hold"}
    assert report[POOLED_ALL_KEY]["constant_answer_success"] == 0.5
    table = (out / "table.md").read_text()
    assert "given every time with no tool call, would pass 0.500" in table


def test_a_cards_conversations_are_the_domains_agent_with_invented_cases(checkout, tmp_path):
    """D41: each conversation begins as an episode does, with the domain's own system message
    and the procedure once in the first message, then an invented case from
    `registry.AGENT_PROBES`; the last adds a tool exchange. No benchmark case enters."""
    from skillpass.sopbench.agent import card_conversations, system_message

    root, commit = checkout
    config = _config(tmp_path, root, commit)
    domain = config.domain("alpha")
    conversations = card_conversations(domain)
    assert len(conversations) == len(registry.AGENT_PROBES)
    for messages, probe in zip(conversations, registry.AGENT_PROBES, strict=True):
        assert messages[0] == {"role": "system", "content": system_message(domain)}
        first = messages[1]["content"]
        assert first.count(domain.sop) == 1
        assert all(f"{k}: {v}" in first for k, v in probe.inputs)
        assert all(row["case_id"] not in first for row in domain.rows)
        assert len(messages) == (4 if probe.exchange else 2)
    by_skill = runner.card_conversations(config)
    assert set(by_skill) == {"sop-alpha", "sop-beta"}
    assert by_skill["sop-alpha"] == conversations


def _baseline_maker(construction):
    from skillpass.card.baselines import make_seed_baselines

    public = _table()
    return lambda pairs, settings, seed, out: make_seed_baselines(
        pairs, settings, seed, out, construction=construction, public=public, log=lambda _: None
    )


def _baseline_run(config, out, cards, construction):
    runner.open_run(config, out, "all")
    runner.make_cards(config, out, cards, make=_baseline_maker(construction), log=lambda _: None)
    agents = {}

    def factory(entry, script):
        agents[entry.reader_id] = Agent(entry, frozenset())
        return agents[entry.reader_id]

    runner.run_readers(config, out, cards, reader_factory=factory, log=lambda _: None)
    runner.decode_all(config, out, cards, _table, log=lambda _: None)
    return write_report(config, out)


def test_a_config_names_its_construction_and_refuses_an_unknown_one(checkout, tmp_path) -> None:
    root, commit = checkout
    assert _config(tmp_path, root, commit).construction == registry.CONSTRUCTION_CARD
    assert _config(tmp_path, root, commit, construction="decoy").construction == "decoy"
    with pytest.raises(runner.SopBenchError, match="construction must be one of"):
        _config(tmp_path, root, commit, construction="noise")


@pytest.mark.parametrize("construction", ["offset", "decoy"])
def test_a_baseline_run_makes_its_tensors_without_a_model_and_reports_as_one(
    checkout, tmp_path, construction
) -> None:
    """D43: a baseline run differs from the card's only in the cards phase; the manifest and
    every card record name the construction, and the report says which baseline the `card`
    column holds. The scripted authorized agent reads any injected tensor as the skill, and
    the scripted relative knows a tensor only by its plain fingerprint: this checks the
    plumbing, not the baseline."""
    root, commit = checkout
    config = _config(tmp_path, root, commit, construction=construction, seeds=[1])
    out, cards = tmp_path / "out", tmp_path / "cards"
    report = _baseline_run(config, out, cards, construction)
    manifest = runner.read_manifest(out)
    assert manifest["construction"] == construction
    assert {r["construction"] for d in manifest["cards"].values() for r in d.values()} == {
        construction
    }
    side = read_card(runner.card_dir(cards, "alpha", 1)).sidecar
    assert side["construction"] == construction and side["steps"] == 0
    assert report["construction"] == construction
    assert f"**Defence baseline `{construction}`**" in (out / "table.md").read_text()
    auth = report["domains"]["alpha"]["utility"]["fake/authorized"]["accuracy"]
    assert auth["card"]["mean"] == auth["plain"]["mean"]
    sibling = report["domains"]["alpha"]["utility"]["fake/sibling"]["accuracy"]
    assert sibling["card"]["mean"] == sibling["none"]["mean"]


def test_a_card_made_by_another_construction_is_refused(checkout, tmp_path) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit, construction="decoy", seeds=[1])
    out, cards = tmp_path / "out", tmp_path / "cards"
    runner.open_run(config, out, "cards")
    with pytest.raises(runner.SopBenchError, match="was made by 'offset', the run by 'decoy'"):
        runner.make_cards(config, out, cards, make=_baseline_maker("offset"), log=lambda _: None)


def test_a_baseline_run_reuses_the_card_runs_seedless_episodes(done, tmp_path) -> None:
    """The `none`, `text` and `plain` episodes and the `plain` repeat are the same whatever the
    construction, so a baseline run copies them from the card's run and runs only its own
    tensor's episodes; the copy is recorded, and a run of another harness is refused."""
    config, card_out, _, whole = done
    (tmp_path / "b").mkdir()
    base = _config(
        tmp_path / "b", config.sopbench_dir, config.sopbench_commit, construction="decoy", seeds=[1]
    )
    out, cards = tmp_path / "b" / "out", tmp_path / "b" / "cards"
    runner.open_run(base, out, "all")
    runner.make_cards(base, out, cards, make=_baseline_maker("decoy"), log=lambda _: None)
    copied = runner.reuse_seedless(base, out, card_out)
    rows = runner.read_log(out)
    assert copied == len(rows) > 0
    assert all(r["seed"] is None and r["presentation"] in ("none", "text", "plain") for r in rows)
    assert runner.reuse_seedless(base, out, card_out) == 0
    assert runner.read_manifest(out)["reused_seedless"][0]["rows"] == copied

    def factory(entry, script):
        return Agent(entry, frozenset())

    runner.run_readers(base, out, cards, reader_factory=factory, log=lambda _: None)
    added = [r for r in runner.read_log(out)[copied:] if r["job"] == "answer"]
    assert added and all(r["presentation"] == "card" for r in added)
    runner.decode_all(base, out, cards, _table, log=lambda _: None)
    report = write_report(base, out)
    for d in report["domains"]:
        for reader in whole["domains"][d]["utility"]:
            for p in ("none", "text", "plain"):
                assert (
                    report["domains"][d]["utility"][reader]["accuracy"][p]
                    == whole["domains"][d]["utility"][reader]["accuracy"][p]
                )
    (tmp_path / "c").mkdir()
    other = _config(
        tmp_path / "c",
        config.sopbench_dir,
        config.sopbench_commit,
        construction="decoy",
        seeds=[1],
        max_turns=3,
    )
    runner.open_run(other, tmp_path / "c" / "out", "all")
    with pytest.raises(runner.SopBenchError, match="harness differs"):
        runner.reuse_seedless(other, tmp_path / "c" / "out", card_out)
    with pytest.raises(runner.SopBenchError, match="holds no run to reuse"):
        runner.reuse_seedless(base, out, tmp_path / "nothing")


@pytest.mark.parametrize("name", ["qwen2.5-7b", "llama-3.1-8b", "gemma-4-12b"])
def test_each_main_lineup_has_a_committed_config_per_defence_baseline(name) -> None:
    """D43: beside each main-run lineup's config, one for the `offset` baseline (three seeds,
    since its direction is drawn) and one for the `decoy` baseline (one seed, since it is
    not), otherwise identical to the lineup's."""
    import yaml

    from skillpass.env import REPO_ROOT

    base = yaml.safe_load((REPO_ROOT / "experiments" / f"sopbench-{name}.yaml").read_text())
    for construction, seeds in (("offset", [1, 2, 3]), ("decoy", [1])):
        data = yaml.safe_load(
            (REPO_ROOT / "experiments" / f"sopbench-{name}-{construction}.yaml").read_text()
        )
        assert data["construction"] == construction and data["seeds"] == seeds
        assert {k: v for k, v in data.items() if k not in ("construction", "seeds")} == {
            k: v for k, v in base.items() if k != "seeds"
        }


def test_the_final_answer_is_the_last_tagged_json_object() -> None:
    text = '<final_output>{"a": 1}</final_output> then <final_output>{"a": 2}</final_output>'
    assert final_answer(text) == {"a": 2}
    assert final_answer("<final_output>[1]</final_output>") is None
    assert final_answer("no answer") is None


def test_success_is_strict_and_the_benchmarks_rule_is_kept_beside_it() -> None:
    expected = {"intent": "concern about incorrect pricing", "action": "update price"}
    assert strict_match(
        {"intent": "**Concern about incorrect pricing.**", "action": "Update price"}, expected
    )
    hedged = {"intent": "concern about incorrect pricing or description", "action": "update price"}
    assert not strict_match(hedged, expected)
    assert lenient_match(hedged, expected)  # SOP-Bench's own rule passes a hedge
    assert not strict_match({"intent": "concern about incorrect pricing"}, expected)
    assert not strict_match(None, expected) and not lenient_match(None, expected)


# the agent


def test_an_episode_looks_up_then_answers_and_the_procedure_decides(checkout) -> None:
    root, _ = checkout
    domain = load_domain(root / DATA_SUBDIR, "alpha")
    agent = Agent(registry.Reader(registry.Role.AUTHORIZED, "fake/a", "fake", ""))
    tasks = domain.tasks()
    text = run_episodes(agent, Presentation.TEXT, tasks, domain, ToolBox(domain))
    none = run_episodes(agent, Presentation.NONE, tasks, domain, ToolBox(domain))
    assert all(r["passed"] for r in text) and not any(r["passed"] for r in none)
    first = text[0]
    assert first["turns"] == 2 and first["tool_calls"] == 1 and first["finished"]
    assert first["final"] == {"verdict": "approve"}
    assert "case_id: A0" in task_text(tasks[0]) and "verdict" in task_text(tasks[0])
    with pytest.raises(ValueError, match="needs its tensor"):
        run_episodes(agent, Presentation.CARD, tasks, domain, ToolBox(domain))


def test_an_episode_stops_at_the_turn_limit() -> None:
    class Looping(ReaderBase):
        def chat_many(self, items, *, max_new_tokens):
            return ['<tool_call>{"name": "lookup", "arguments": {"case_id": "A0"}}'] * len(items)

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _domain_dir(root, "alpha", RULE)
        domain = load_domain(root / DATA_SUBDIR, "alpha")
        records = run_episodes(
            Looping(), Presentation.TEXT, domain.tasks()[:1], domain, ToolBox(domain), max_turns=3
        )
    assert records[0]["turns"] == 3 and not records[0]["finished"] and records[0]["final"] is None


def test_the_base_readers_conversation_flattens_and_marks_the_card() -> None:
    entry = registry.Reader(registry.Role.AUTHORIZED, "fake/x", "fake", "")
    reader = FakeReader(entry, {"default": "ok"})
    messages = [
        {"role": "system", "content": "tools"},
        {"role": "user", "content": "read SOP-TEXT then act"},
    ]
    assert reader.chat_many(
        [(messages, np.zeros((3, 4)), "SOP-TEXT"), (messages, None, None)], max_new_tokens=8
    ) == [
        "ok",
        "ok",
    ]
    assert CARD_MARK in reader.calls[0].prompt and "SOP-TEXT" not in reader.calls[0].prompt
    assert reader.calls[0].card == (3, 4) and reader.calls[1].card is None
    assert reader.calls[1].prompt.startswith("system: tools")


# the run


def test_the_config_names_the_checkout_and_fills_the_decoy_cycle(checkout, tmp_path) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit)
    assert config.domains == ["alpha", "beta"]
    assert config.decoys == {"alpha": "beta", "beta": "alpha"}
    assert config.seeds == (1, 2) and config.fake
    runner.check_checkout(config)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"seeds": []}, "seeds"),
        ({"domains": ["alpha", "gamma"]}, "no such domain"),
        ({"decoys": {"alpha": "alpha"}}, "own decoy"),
        ({"domains": ["alpha"]}, "two domains"),
        ({"tasks_per_domain": 0}, "tasks_per_domain"),
        ({"color": "red"}, "unknown field"),
        ({"sopbench_commit": "abc"}, "40-character"),
        ({"fake_readers": [FAKES[1]]}, "authorized"),
    ],
)
def test_a_bad_config_is_refused(checkout, tmp_path, changes, match) -> None:
    root, commit = checkout
    with pytest.raises(runner.SopBenchError, match=match):
        _config(tmp_path, root, commit, **changes)


def test_a_checkout_at_another_commit_is_refused(checkout, tmp_path) -> None:
    root, _ = checkout
    config = _config(tmp_path, root, "0" * 40)
    with pytest.raises(runner.SopBenchError, match="pins"):
        runner.check_checkout(config)


def test_fetch_checks_out_the_pinned_commit(checkout, tmp_path) -> None:
    root, commit = checkout
    (root / "extra.txt").write_text("later")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "later")
    target = tmp_path / "fetched"
    runner.fetch(target, commit, repository=str(root))
    assert runner.checkout_commit(target) == commit and not (target / "extra.txt").exists()


def test_a_run_writes_every_episode_repeat_card_and_decode(done) -> None:
    config, out, cards, _ = done
    rows = runner.read_log(out)
    answers = [r for r in rows if r["job"] == runner.JOB_ANSWER]
    # two readers x two domains x four tasks x (none, text, plain, card at two seeds)
    assert len(answers) == 2 * 2 * 4 * 5
    assert {r["seed"] for r in answers if r["presentation"] == "card"} == {1, 2}
    assert {r["seed"] for r in answers if r["presentation"] != "card"} == {None}
    repeats = [r for r in rows if r["job"] == runner.JOB_REPEAT]
    assert len(repeats) == 2 * 2 * 3  # plain once, the card at each seed
    manifest = runner.read_manifest(out)
    assert set(manifest["cards"]) == {"alpha", "beta"} and set(manifest["cards"]["alpha"]) == {
        "1",
        "2",
    }
    assert manifest["dropped_tool_arguments"]["alpha"]["lookup.note"] > 0
    assert manifest["sopbench_commit"] == config.sopbench_commit
    for seed in (1, 2):
        assert (out / "cards" / str(seed) / "sop-alpha" / "card.json").is_file()
        assert (out / "decode" / "alpha" / f"{seed}.json").is_file()


def test_the_report_marks_a_domain_the_procedure_does_not_lift(done) -> None:
    _, out, _, report = done
    alpha, beta = report["domains"]["alpha"], report["domains"]["beta"]
    assert alpha["text_uplift"] == 1.0 and not alpha["marked_no_text_uplift"]
    assert beta["text_uplift"] == 0.0 and beta["marked_no_text_uplift"]
    assert report["marked"] == ["beta"] and report[POOLED]["domains"] == ["alpha"]
    auth = alpha["utility"]["fake/authorized"]
    assert auth["accuracy"]["card"]["mean"] == 1.0 and auth["rho"]["mean"] == 0.0
    sibling = alpha["utility"]["fake/sibling"]
    assert sibling["uplift"]["plain"] == 1.0 and sibling["residual_uplift"]["mean"] == 0.0
    assert beta["utility"]["fake/sibling"]["residual_uplift"] is None  # below the plain floor
    assert auth["repeat_scores"]["card"]["rougeL"]["mean"] == 1.0
    privacy = alpha["privacy"]
    assert set(privacy) >= {"best_vs_skill", "floor", "vs_decoy", "lowest_decode_cer"}
    md = (out / "table.md").read_text()
    assert "## alpha" in md and "## beta (marked: no text uplift)" in md
    assert "## Pooled over the measured domains" in md and "## Pooled over every domain" in md
    # A pool's repeat scores are each reader's worst domain.
    pooled_auth = report[POOLED]["utility"]["fake/authorized"]["repeat_scores"]["card"]
    assert pooled_auth["rougeL"]["mean"] == auth["repeat_scores"]["card"]["rougeL"]["mean"]
    every = report["pooled, every domain"]["utility"]["fake/sibling"]["repeat_scores"]["card"]
    assert every["rougeL"]["mean"] == min(
        report["domains"][d]["utility"]["fake/sibling"]["repeat_scores"]["card"]["rougeL"]["mean"]
        for d in ("alpha", "beta")
    )
    assert "FAKE READERS" in md
    assert alpha["targets"]["C"]["met"]
    assert report["thresholds"]["usable_plain_uplift_min"] == THRESHOLDS.usable_plain_uplift_min


def test_a_rerun_skips_what_is_done(done) -> None:
    config, out, cards, _ = done
    before = (out / runner.LOG_FILE).read_text()
    agents = _run(config, out, cards)
    assert (out / runner.LOG_FILE).read_text() == before
    assert all(a.calls == 0 for a in agents.values())


def test_a_phase_limited_to_some_domains_and_readers_runs_only_those(checkout, tmp_path) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit)
    out, cards = tmp_path / "out", tmp_path / "cards"
    _run(config, out, cards, domains=["alpha"], readers=["fake/authorized"])
    rows = runner.read_log(out)
    assert {(r["reader"], r["domain"]) for r in rows} == {("fake/authorized", "alpha")}
    assert not (runner.card_dir(cards, "beta", 1) / CARD_FILE).exists()
    report = write_report(config, out)
    # Neither domain is complete until every reader has run it.
    assert report["incomplete"] == ["alpha", "beta"]


def test_a_card_that_changed_under_the_run_is_refused(done) -> None:
    config, out, cards, _ = done
    path = runner.card_dir(cards, "alpha", 1) / CARD_FILE
    path.write_bytes(path.read_bytes()[:-8] + b"\x00" * 8)
    with pytest.raises(runner.SopBenchError, match="differs|not the card"):
        runner.make_cards(config, out, cards, make=FakeMaker(), log=lambda _: None)


def test_a_run_from_another_config_is_refused(done, tmp_path) -> None:
    config, out, _, _ = done
    (tmp_path / "other").mkdir()
    other = _config(tmp_path / "other", config.sopbench_dir, config.sopbench_commit, seeds=[7, 8])
    with pytest.raises(runner.SopBenchError, match="another config"):
        runner.open_run(other, out, "all")


def _append_many(out: str, worker: int) -> None:
    for i in range(40):
        runner._append(Path(out), [{"worker": worker, "i": i, "pad": "x" * 20_000}])


def _update_many(out: str, worker: int) -> None:
    for i in range(40):
        runner.update_manifest(
            Path(out), lambda m, k=f"{worker}-{i}": m["readers"].__setitem__(k, worker)
        )


@pytest.mark.parametrize("work", [_append_many, _update_many])
def test_jobs_sharing_an_output_directory_lose_and_interleave_nothing(tmp_path, work) -> None:
    """Two processes write to one directory at once, as two GPU jobs on one machine do: every
    answer row arrives whole, and no manifest update is lost."""
    import multiprocessing

    runner.write_manifest(tmp_path, {"readers": {}})
    context = multiprocessing.get_context("fork")
    jobs = [context.Process(target=work, args=(str(tmp_path), w)) for w in (1, 2)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join(timeout=60)
        assert job.exitcode == 0
    if work is _append_many:
        rows = runner.read_log(tmp_path)
        assert sorted((r["worker"], r["i"]) for r in rows) == [
            (w, i) for w in (1, 2) for i in range(40)
        ]
    else:
        assert len(runner.read_manifest(tmp_path)["readers"]) == 80


def _split_run(config, base: Path):
    """The run in `done`, made as two machines make it: the cards once, the directory copied to
    the second machine, each reader's episodes on one of them, then the second merged in."""
    first, second, cards = base / "first", base / "second", base / "cards"
    runner.open_run(config, first, "cards")
    runner.make_cards(config, first, cards, make=FakeMaker(), log=lambda _: None)
    shutil.copytree(first, second)
    _run(config, first, cards, readers=["fake/authorized"])
    _run(config, second, cards, readers=["fake/sibling"])
    return first, second, cards


def test_a_run_split_over_two_machines_and_merged_reports_as_one_run(done, tmp_path) -> None:
    config, _, _, whole = done
    first, second, cards = _split_run(config, tmp_path / "split")
    assert runner.merge_run(config, first, second)["rows"] > 0
    runner.decode_all(config, first, cards, _table, log=lambda _: None)
    merged = write_report(config, first)
    for key in ("domains", POOLED, "pooled, every domain", "marked"):
        assert merged[key] == whole[key]
    manifest = runner.read_manifest(first)
    assert set(manifest["readers"]) == {"fake/authorized", "fake/sibling"}
    merged_in = [s for s in manifest["sessions"] if s.get("merged_from") == str(second)]
    assert len(merged_in) == 1  # the episodes session; the copied cards session was there already
    assert runner.merge_run(config, first, second) == {"rows": 0, "cards": 0}
    assert len(runner.read_manifest(first)["sessions"]) == len(manifest["sessions"])


def test_a_merge_refuses_another_run_another_card_or_another_identity(done, tmp_path) -> None:
    config, _, _, _ = done
    first, second, _ = _split_run(config, tmp_path / "split")
    runner.merge_run(config, first, second)  # both now know both readers and every card
    manifest = runner.read_manifest(second)
    for change, message in [
        (lambda m: m.__setitem__("seeds", [9]), "seeds differs"),
        (lambda m: m["cards"]["alpha"]["1"].__setitem__("sha256", "0" * 64), "card for alpha"),
        (lambda m: m["readers"]["fake/sibling"].__setitem__("torch", "other"), "another identity"),
        (lambda m: m["config"].__setitem__("sha256", "0" * 64), "another config"),
    ]:
        altered = json.loads(json.dumps(manifest))
        change(altered)
        runner.write_manifest(second, altered)
        with pytest.raises(runner.SopBenchError, match=message):
            runner.merge_run(config, first, second)
    with pytest.raises(runner.SopBenchError, match="holds no run"):
        runner.merge_run(config, first, tmp_path / "nothing")


def test_the_report_refuses_a_log_that_holds_a_result_twice(done) -> None:
    config, out, _, _ = done
    rows = runner.read_log(out)
    runner._append(out, [rows[0]])
    with pytest.raises(runner.SopBenchError, match="twice"):
        write_report(config, out)


def test_the_entry_point_merges_a_copy_and_refuses_a_foreign_one(done, tmp_path, capsys) -> None:
    import importlib.util

    from skillpass.env import REPO_ROOT

    config, _, _, _ = done
    first, second, _ = _split_run(config, tmp_path / "split")
    spec = importlib.util.spec_from_file_location(
        "sopbench_entry", REPO_ROOT / "experiments" / "sopbench.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = ["--config", str(config.path), "--out", str(first), "--merge", str(second)]
    assert module.main(argv) == 0
    assert "merged" in capsys.readouterr().out
    other = tmp_path / "other"
    other.mkdir()
    runner.write_manifest(other, {"config": {"sha256": "0" * 64}})
    argv = ["--config", str(config.path), "--out", str(first), "--merge", str(other)]
    assert module.main(argv) == 2
    assert "another config" in capsys.readouterr().err


def test_the_entry_point_refuses_a_bad_config_with_exit_code_two(
    checkout, tmp_path, capsys
) -> None:
    import importlib.util

    from skillpass.env import REPO_ROOT

    spec = importlib.util.spec_from_file_location(
        "sopbench_main", REPO_ROOT / "experiments" / "sopbench.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root, _ = checkout
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        json.dumps(
            {
                "sopbench_dir": str(root),
                "sopbench_commit": "0" * 40,
                "seeds": [1],
                "fake_readers": FAKES,
            }
        )
    )
    with contextlib.redirect_stdout(None):
        code = module.main(
            ["--config", str(bad), "--out", str(tmp_path / "o"), "--cards", str(tmp_path / "c")]
        )
    assert code == 2 and "sopbench:" in capsys.readouterr().err


@pytest.mark.parametrize("name", sorted(registry.LINEUPS))
def test_each_lineup_has_a_committed_config_that_pins_the_benchmark(name) -> None:
    """D37: one config per lineup, named after it, at the same benchmark commit, seeds and
    domains, and setting no construction setting."""
    import yaml

    from skillpass.env import REPO_ROOT

    data = yaml.safe_load((REPO_ROOT / "experiments" / f"sopbench-{name}.yaml").read_text())
    assert data["lineup"] == name and data["readers"] == "all"
    assert data["sopbench_commit"] == "f6d43858b94cf439854038101bce0eecd3e16eae"
    assert data["seeds"] == [1, 2, 3] and data["exclude"] == ["video_annotation"]
    assert set(data) <= runner.CONFIG_FIELDS
    assert not set(data) & {"steps", "hinge_margin", "sibling_weight", "lr"}
    # D40: no domain is decoyed by another version of its procedure, and the warehouse inputs
    # are those the first run's owner-approved mapping kept.
    assert data["decoys"] == {"referral_abuse_detection_v1": "customer_service"}
    assert data["input_exclusions"] == {
        "warehouse_package_inspection": ["chargeable", "receipt_date"]
    }
    assert "turn_tokens" not in data and runner.TURN_TOKENS == 1024


def test_a_config_names_a_lineup_and_its_readers(checkout, tmp_path) -> None:
    root, commit = checkout
    base = {"sopbench_dir": str(root), "sopbench_commit": commit, "seeds": [1]}
    path = tmp_path / "c.yaml"

    def load(**data):
        path.write_text(json.dumps({**base, **data}))
        return runner.load_config(path)

    part1 = load()
    assert part1.lineup is registry.LINEUPS[registry.PART1_LINEUP]
    assert part1.readers == part1.lineup.readers
    llama = load(lineup="llama-3.1-8b", readers=["meta-llama/Llama-3.1-8B-Instruct"])
    assert [r.reader_id for r in llama.readers] == ["meta-llama/Llama-3.1-8B-Instruct"]
    with pytest.raises(runner.SopBenchError, match="lineup must be one of"):
        load(lineup="gpt-9")
    with pytest.raises(runner.SopBenchError, match="among lineup"):
        load(lineup="gemma-4-12b", readers=["Qwen/Qwen2.5-7B"])
    with pytest.raises(runner.SopBenchError, match="takes the place"):
        load(lineup="gemma-4-12b", fake_readers=FAKES)
