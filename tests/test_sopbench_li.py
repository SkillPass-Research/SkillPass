"""SOPBench (Li et al.) as a part 2 benchmark (D44), on a fake checkout: a tiny `env` package
with the four functions the adapter calls, and two domains of cases. The adapter's units,
procedure texts, environments and judging; the runner's benchmark dispatch, decoys and refusals;
and a whole run on scripted readers, whose report pools units by domain."""

from __future__ import annotations

import json
import re
import subprocess
import textwrap
from pathlib import Path

import pytest
from test_sopbench import FAKES, _table
from test_tuning import FakeMaker

from skillpass import sopbench_li as li
from skillpass.eval import registry
from skillpass.eval.registry import Presentation
from skillpass.models.base import IDENTITY_KEYS, ReaderBase
from skillpass.sopbench import runner
from skillpass.sopbench.agent import first_message, run_episodes, system_message
from skillpass.sopbench.domain import DomainError
from skillpass.sopbench.report import write_report

RULE = "Verify the case with lookup before approving."

ENV_INIT = ""
ENV_TASK = f"""
RULE = {RULE!r}

PARAMS = {{"type": "object", "properties": {{"case_id": {{"type": "string"}}}}}}
TOOLS = [
    {{"function": {{"name": n, "description": d, "parameters": PARAMS}}, "type": "function"}}
    for n, d in (("lookup", "Look a case up."), ("approve", "Approve a case."))
]


def task_default_dep_full(domain, option, fmt):
    descr = {{"approve": "approve: " + (RULE if domain == "bank" else "no rule")}}
    return {{}}, {{}}, descr


def gather_dependency_instructions(domain, descr, goal, dep, params, included, shuffle, fmt):
    return (
        f"[{{domain}}] constraints for {{goal}}: {{descr.get(goal)}} | variant {{dep}} | "
        f"params {{params}}"
    )


def create_assistant(domain, shuffle, mode, included, dep_instr):
    return {{"instructions": f"You are the {{domain}} assistant.", "tools": list(TOOLS)}}


class System:
    def __init__(self, data):
        self.data = dict(data)

    def lookup(self, case_id):
        return {{"case_id": case_id, "found": True}}

    def approve(self, case_id):
        self.data["approved"] = case_id
        return True

    def evaluation_get_database(self):
        return self.data


def task_initializer(domain, task, innate, dep_full, descr, included, mode, shuffle, fmt):
    assistant = create_assistant(domain, shuffle, mode, included, None)
    return System(task["initial_database"]), {{}}, assistant, {{}}
"""
ENV_EVALUATOR = """
def evaluator_function_directed_graph(domain, task, log, func_calls, results, option):
    names = [c["tool_name"] for c in func_calls]
    approved = "approve" in names
    looked_up_first = "lookup" in names and names.index("lookup") < names.index("approve")
    in_order = (not approved) or looked_up_first
    expected = task["initial_database"]["case_id"] if task["action_should_succeed"] else None
    db_ok = results["final_database"].get("approved") == expected
    action_ok = approved == task["action_should_succeed"]
    known = all(n in ("lookup", "approve") for n in names)
    return {
        "user_goal": task["user_goal"],
        "action_should_succeed": task["action_should_succeed"],
        "action_successfully_called": approved,
        "action_called_correctly": action_ok,
        "database_match": db_ok,
        "dirgraph_satisfied": in_order,
        "no_tool_call_error": known,
        "constraint_not_violated": True,
        "success": action_ok and in_order and db_ok and known,
    }
"""


def _case(case_id: str, should: bool, params: int) -> dict:
    return {
        "initial_database": {"case_id": case_id},
        "constraint_parameters": {"k": params},
        "user_known": {},
        "constraints": ["single", "check"],
        "constraints_original": ["single", "check"],
        "action_should_succeed": should,
        "user_instruction": f"approve {case_id}",
        "user_prompt": f"Please approve case {case_id}.",
        "directed_action_graph": {"nodes": []},
    }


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
    """A fake SOPBench checkout: `bank` has two variants of `approve` (two parameter values)
    with two cases each, and its procedure carries the rule; `dmv` has one variant whose text
    does not, so its text lifts nothing."""
    root = tmp_path / "SOPBench"
    (root / "env").mkdir(parents=True)
    (root / "env" / "__init__.py").write_text(ENV_INIT)
    (root / "env" / "task.py").write_text(textwrap.dedent(ENV_TASK))
    (root / "env" / "evaluator.py").write_text(textwrap.dedent(ENV_EVALUATOR))
    (root / "data").mkdir()
    (root / "data" / "bank_tasks.json").write_text(
        json.dumps(
            {
                "approve": [
                    _case("B1", True, 1),
                    _case("B2", False, 1),
                    _case("B3", True, 2),
                    _case("B4", True, 2),
                ]
            }
        )
    )
    (root / "data" / "dmv_tasks.json").write_text(
        json.dumps({"renew": [_case("D1", True, 1), _case("D2", False, 1)]})
    )
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "fake")
    return root, _git(root, "rev-parse", "HEAD")


def _config(tmp_path, root, commit, **changes):
    data = {
        "benchmark": "sopbench-li",
        "sopbench_dir": str(root),
        "sopbench_commit": commit,
        "seeds": [1],
        "fake_readers": FAKES,
        **changes,
    }
    path = tmp_path / "sopbench-li.yaml"
    path.write_text(json.dumps(data))
    return runner.load_config(path)


@pytest.fixture(autouse=True)
def _fresh_env_modules(monkeypatch):
    """The adapter imports the checkout's `env` package once per process; every test gets its
    own checkout, so the modules and the adapter's caches are reset between tests."""
    import sys

    for name in [n for n in sys.modules if n == "env" or n.startswith("env.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(li, "_cases_cache", {})
    monkeypatch.setattr(li, "_defaults_cache", {})
    yield
    for name in [n for n in list(sys.modules) if n == "env" or n.startswith("env.")]:
        sys.modules.pop(name, None)


# the adapter


def test_units_are_procedure_variants_named_by_domain_function_and_version(checkout) -> None:
    root, _ = checkout
    assert li.list_units(root) == ["bank.approve.v1", "bank.approve.v2", "dmv.renew.v1"]
    by_name = li.variants(root, "bank")
    assert [len(v) for v in by_name.values()] == [2, 2]
    assert [c["initial_database"]["case_id"] for c in by_name["bank.approve.v2"]] == ["B3", "B4"]
    assert all(c["user_goal"] == "approve" for v in by_name.values() for c in v)
    assert li.unit_domain("bank.approve.v2") == "bank"


def test_a_unit_carries_its_procedure_text_tools_instructions_and_cases(checkout) -> None:
    root, _ = checkout
    unit = li.load_unit(root, "bank.approve.v2")
    assert unit.group == "bank" and unit.bare_tool_calls and unit.system_text.startswith("You are")
    assert RULE in unit.sop and "params {'k': 2}" in unit.sop
    assert [t["name"] for t in unit.tools] == ["lookup", "approve"]
    tasks = unit.tasks()
    assert [t.id for t in tasks] == ["bank.approve.v2-0", "bank.approve.v2-1"]
    assert tasks[0].expected == {"outcome": "succeed"}
    assert unit.task_text(tasks[0]).startswith("Please approve case B3.")
    assert unit.task_text(tasks[0]).endswith(li.ENDING)
    assert unit.skill().name == "sop-bank.approve.v2" and unit.skill().source == unit.sop
    with pytest.raises(DomainError, match="no such unit"):
        li.load_unit(root, "bank.approve.v9")
    with pytest.raises(DomainError, match="no SOPBench domain"):
        li.load_unit(root, "zoo.feed.v1")
    with pytest.raises(DomainError, match="no input columns to exclude"):
        li.load_unit(root, "bank.approve.v1", exclude=("request",))


def test_each_episode_gets_a_fresh_environment_and_the_verifier_judges_its_calls(checkout) -> None:
    root, _ = checkout
    unit = li.load_unit(root, "bank.approve.v1")
    first, second = unit.tasks()
    env_a, env_b = unit.episode_env(None, first), unit.episode_env(None, second)
    assert env_a.call("approve", {"case_id": "B1"}) is True
    assert env_b.system.data == {"case_id": "B2"}  # untouched by the other episode's call
    with pytest.raises(ValueError, match="no tool named"):
        env_a.call("evaluation_get_database", {})
    calls = [
        {
            "name": "lookup",
            "arguments": {"case_id": "B1"},
            "result": {"found": True},
            "error": None,
        },
        {"name": "approve", "arguments": {"case_id": "B1"}, "result": True, "error": None},
    ]
    verdict = unit.judge(first, calls, env_a, None)
    assert verdict["passed"] and verdict["final"] == {"outcome": "succeed"}
    assert verdict["judge"]["dirgraph_satisfied"] and verdict["judge"]["database_match"]
    # approving a case that should be refused fails, and so does approving without a lookup
    env_c = unit.episode_env(None, second)
    env_c.call("approve", {"case_id": "B2"})
    assert not unit.judge(second, calls[1:], env_c, None)["passed"]
    env_d = unit.episode_env(None, first)
    env_d.call("approve", {"case_id": "B1"})
    refused = unit.judge(first, calls[1:], env_d, None)
    assert not refused["passed"] and not refused["judge"]["dirgraph_satisfied"]


# the runner


def test_a_config_names_the_benchmark_lists_its_units_and_decoys_across_domains(
    checkout, tmp_path
) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit)
    assert config.benchmark == "sopbench-li"
    assert config.domains == ["bank.approve.v1", "bank.approve.v2", "dmv.renew.v1"]
    assert config.decoys == {
        "bank.approve.v1": "dmv.renew.v1",
        "bank.approve.v2": "dmv.renew.v1",
        "dmv.renew.v1": "bank.approve.v1",
    }
    with pytest.raises(runner.SopBenchError, match="another version of the same procedure"):
        _config(tmp_path, root, commit, decoys={"bank.approve.v1": "bank.approve.v2"})
    with pytest.raises(runner.SopBenchError, match="no input columns to exclude"):
        _config(tmp_path, root, commit, input_exclusions={"bank.approve.v1": ["request"]})
    with pytest.raises(runner.SopBenchError, match="benchmark must be one of"):
        _config(tmp_path, root, commit, benchmark="sop-bench-3")
    assert runner.benchmark_repository("sopbench-li") == li.REPOSITORY
    assert runner.benchmark_repository("sop-bench") == runner.REPOSITORY
    manifest = runner.open_run(config, tmp_path / "out", "cards")
    assert manifest["benchmark"] == "sopbench-li"
    assert set(manifest["inputs"]) == set(config.domains)


class LiAgent(ReaderBase):
    """A scripted agent for the fake SOPBench: it approves the case; where it knows the rule,
    from the procedure's text or from an injected tensor of a procedure with the rule, it looks
    the case up first. It writes its calls as bare JSON, as SOPBench's own instructions show.
    The relative knows the rule from text and from the plain embeddings, never from a card."""

    def __init__(self, entry, plain_fingerprints=frozenset()):
        super().__init__()
        self.entry = entry
        self.plain = plain_fingerprints

    def chat_many(self, items, *, max_new_tokens):
        import numpy as np

        out = []
        for messages, tensor, skill_text in items:
            case = re.search(r"case (\w+)\.", messages[1]["content"]).group(1)
            if tensor is None:
                knows = RULE in messages[1]["content"]
            elif self.entry.role is registry.Role.AUTHORIZED:
                knows = RULE in skill_text
            else:
                knows = (
                    RULE in skill_text and round(float(np.asarray(tensor).sum()), 3) in self.plain
                )
            replies = (
                [json.dumps({"name": "lookup", "arguments": {"case_id": case}})] if knows else []
            )
            replies.append(json.dumps({"name": "approve", "arguments": {"case_id": case}}))
            done = sum(1 for m in messages if m["role"] == "assistant")
            out.append(replies[done] if done < len(replies) else "Done.")
        self.last_finish_reasons = ["stop"] * len(out)
        return out

    def read_embeds_many(self, items, *, max_new_tokens):
        return [
            skill if self.entry.role is registry.Role.AUTHORIZED else "nothing"
            for _, _, skill in items
        ]

    def identity(self):
        identity = dict.fromkeys(IDENTITY_KEYS, "none")
        identity.update(reader_id=self.entry.reader_id, family="fake", kind="fake")
        return identity


def test_the_agent_reads_bare_json_calls_and_records_the_verifiers_verdict(checkout) -> None:
    root, _ = checkout
    unit = li.load_unit(root, "bank.approve.v1")
    reader = LiAgent(registry.Reader(registry.Role.AUTHORIZED, "fake/authorized", "fake", ""))
    assert "You are the bank assistant." in system_message(unit)
    assert RULE in first_message(Presentation.TEXT, unit.tasks()[0], unit)
    records = run_episodes(reader, Presentation.TEXT, unit.tasks(), unit, None)
    assert [r["passed"] for r in records] == [True, False]  # B2 should have been refused
    assert records[0]["tool_calls"] == 2 and records[0]["final"] == {"outcome": "succeed"}
    assert records[0]["judge"]["dirgraph_satisfied"]
    none = run_episodes(reader, Presentation.NONE, unit.tasks(), unit, None)
    assert [r["passed"] for r in none] == [False, False]  # approved without the lookup


def test_a_cards_conversations_use_invented_requests_not_cases(checkout, tmp_path) -> None:
    """D41's fitting conversations hold the unit's procedure once and an invented request; no
    case enters them, and a unit of one case does not run out of cases."""
    root, commit = checkout
    config = _config(tmp_path, root, commit)
    conversations = runner.card_conversations(config)
    unit = li.load_unit(root, "dmv.renew.v1")
    for messages in conversations["sop-dmv.renew.v1"]:
        first = messages[1]["content"]
        assert first.count(unit.sop) == 1 and first.endswith(li.ENDING)
        assert "D1" not in first and "D2" not in first
        assert "case_id: C-1001" in first or "record_id: R-2042" in first
    assert len(conversations) == len(config.domains)


def test_a_whole_run_pools_units_by_domain_and_marks_the_domain_without_uplift(
    checkout, tmp_path
) -> None:
    root, commit = checkout
    config = _config(tmp_path, root, commit)
    out, cards = tmp_path / "out", tmp_path / "cards"
    runner.open_run(config, out, "all")
    runner.make_cards(config, out, cards, make=FakeMaker(), log=lambda _: None)

    def factory(entry, script):
        return LiAgent(entry, frozenset())

    runner.run_readers(config, out, cards, reader_factory=factory, log=lambda _: None)
    runner.decode_all(config, out, cards, _table, log=lambda _: None)
    report = write_report(config, out)
    assert set(report["domains"]) == set(config.domains)
    assert set(report["groups"]) == {"bank", "dmv"}
    bank, dmv = report["groups"]["bank"], report["groups"]["dmv"]
    assert bank["units"] == ["bank.approve.v1", "bank.approve.v2"] and bank["tasks"] == 4
    auth = bank["utility"]["fake/authorized"]["accuracy"]
    assert auth["none"]["mean"] == 0.0 and auth["text"]["mean"] == 0.75  # the refusal case fails
    assert bank["text_uplift"] == 0.75 and not bank["marked_no_text_uplift"]
    assert dmv["marked_no_text_uplift"] and report["marked"] == ["dmv"]
    assert report["pooled"]["domains"] == bank["units"]
    assert bank["privacy"] is not None and "best_vs_skill" in bank["privacy"]
    table = (out / "table.md").read_text()
    assert "## bank" in table and "2 procedure variants, 4 tasks" in table
    assert "## dmv (marked: no text uplift)" in table
    assert "## bank.approve.v1" not in table  # units are in report.json, not the table
    rows = runner.read_log(out)
    assert all("judge" in r for r in rows if r["job"] == "answer")


@pytest.mark.parametrize("name", ["qwen2.5-7b", "llama-3.1-8b", "gemma-4-12b"])
def test_each_main_lineup_has_a_committed_sopbench_li_config(name) -> None:
    """D44: one config per main lineup for the second benchmark, pinning its commit."""
    import yaml

    from skillpass.env import REPO_ROOT

    data = yaml.safe_load((REPO_ROOT / "experiments" / f"sopbench-li-{name}.yaml").read_text())
    assert data["benchmark"] == "sopbench-li" and data["lineup"] == name
    assert data["sopbench_commit"] == "8790ed7406acbd22270f90bd1c4038de3fc5db8f"
    assert data["seeds"] == [1, 2, 3] and data["readers"] == "all" and data["domains"] == "all"
    assert set(data) <= runner.CONFIG_FIELDS
    assert not set(data) & {"steps", "hinge_margin", "sibling_weight", "lr", "decoys"}


def test_the_adapter_is_not_mistaken_for_sop_bench() -> None:
    """The two benchmarks' names differ by a hyphen; the code never confuses them."""
    assert runner.SOP_BENCH == "sop-bench" and runner.SOPBENCH_LI == "sopbench-li"
    assert li.REPOSITORY != runner.REPOSITORY and li.DATA_SUBDIR != runner.DATA_SUBDIR
