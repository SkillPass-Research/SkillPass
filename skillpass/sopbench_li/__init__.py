"""SOPBench (Li et al.) as a part 2 benchmark (D44), not to be confused with SOP-Bench (Amazon),
which is `skillpass.sopbench` and the runner both share.

SOPBench, "Evaluating Language Agents at Following Standard Operating Procedures and
Constraints" (arXiv 2503.08669; github.com/Leezekun/SOPBench, code MIT, data CC BY 4.0), has
seven customer-service domains whose procedures are verbalised from a constraint graph: a
domain's default procedure covers every function, and each case replaces the target function's
constraints, and their parameters, with a variant. Its unit of evaluation here is therefore a
*variant*: one procedure text with the cases that share it, named `<domain>.<function>.v<k>`,
pooled in the report under its domain. The user's request is given once, with the user's known
facts; the agent calls the domain's Python tools against a database that starts as the case
says; SOPBench's own verifier judges the calls made, in order, and the final database. No user
is simulated and no model judges.

The checkout at the pinned commit is read in place, like SOP-Bench's: its `env` package is
imported from the checkout and its code runs in-process, as SOP-Bench's tools do.
"""

from __future__ import annotations

import collections
import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skillpass.sopbench.domain import Domain, DomainError, Task

REPOSITORY = "https://github.com/Leezekun/SOPBench"
DATA_SUBDIR = Path("data")
"""Where the cases sit inside a SOPBench checkout: one `<domain>_tasks.json` per domain."""
DOMAINS = ("bank", "dmv", "healthcare", "hotel", "library", "online_market", "university")
DEFAULT_CONSTRAINT_OPTION = "full"
DESCRIPTION_FORMAT = "structured"
ENV_MODE = "prompt"
"""SOPBench's own defaults: every function's constraints, verbalised in its structured form, the
agent given the full tool list."""
ENDING = (
    "\n\nWhen you have completed my request, or cannot assist me with it, reply without a tool "
    "call and say so."
)
OUTCOME_FIELD = "outcome"
SUCCEED, REFUSE = "succeed", "refuse"


def _modules(checkout: Path) -> tuple[Any, Any]:
    """The checkout's `env.task` and `env.evaluator`, imported from it once."""
    root = str(Path(checkout).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from env import evaluator, task  # type: ignore[import-not-found]
    except ImportError as error:
        raise DomainError(f"{checkout} is not a SOPBench checkout: {error}") from error
    return task, evaluator


def _variant_key(case: dict[str, Any]) -> str:
    return json.dumps(
        [case.get("constraints_original"), case.get("constraint_parameters")], sort_keys=True
    )


_cases_cache: dict[tuple[str, float], dict[str, list[dict[str, Any]]]] = {}
_defaults_cache: dict[tuple[str, str], tuple[Any, Any, Any]] = {}


def _read_cases(checkout: Path, domain: str) -> dict[str, list[dict[str, Any]]]:
    """A domain's cases by function, read once per file version: a benchmark of many units
    loads each at every phase, and the file is large."""
    path = Path(checkout) / DATA_SUBDIR / f"{domain}_tasks.json"
    if not path.is_file():
        raise DomainError(f"{path} is missing")
    key = (str(path.resolve()), path.stat().st_mtime)
    if key not in _cases_cache:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise DomainError(f"{path} is not a mapping of functions to cases")
        _cases_cache.clear()
        _cases_cache[key] = data
    return _cases_cache[key]


def _defaults(checkout: Path, domain: str) -> tuple[Any, Any, Any]:
    """A domain's default dependencies and their descriptions, computed once per checkout."""
    key = (str(Path(checkout).resolve()), domain)
    if key not in _defaults_cache:
        task_module, _ = _modules(checkout)
        _defaults_cache[key] = task_module.task_default_dep_full(
            domain, DEFAULT_CONSTRAINT_OPTION, DESCRIPTION_FORMAT
        )
    return _defaults_cache[key]


def variants(checkout: Path, domain: str) -> dict[str, list[dict[str, Any]]]:
    """A domain's variants by unit name, each the cases sharing one procedure text: the target
    function, its original constraints and their parameters. Named in file order."""
    out: dict[str, list[dict[str, Any]]] = {}
    for goal, cases in _read_cases(checkout, domain).items():
        groups: dict[str, list[dict[str, Any]]] = collections.OrderedDict()
        for case in cases:
            groups.setdefault(_variant_key(case), []).append(case)
        for k, group in enumerate(groups.values(), start=1):
            for case in group:
                case = dict(case)
                case["user_goal"] = goal
            out[f"{domain}.{goal}.v{k}"] = [{**c, "user_goal": goal} for c in group]
    return out


def list_units(checkout: Path) -> list[str]:
    """Every unit of every domain the checkout holds, in file order."""
    names = []
    for domain in DOMAINS:
        if (Path(checkout) / DATA_SUBDIR / f"{domain}_tasks.json").is_file():
            names.extend(variants(checkout, domain))
    if not names:
        raise DomainError(f"{Path(checkout) / DATA_SUBDIR} holds no SOPBench domain")
    return names


def unit_domain(name: str) -> str:
    """The SOPBench domain a unit belongs to: the part before the first dot."""
    return name.split(".", 1)[0]


class Env:
    """One episode's environment: a SOPBench domain system, called by tool name. SOPBench's
    tools raise on arguments they do not take, which the agent sees as an error, so nothing is
    dropped; `dropped` is kept for the runner's record."""

    def __init__(self, system: Any) -> None:
        self.system = system
        self.dropped: collections.Counter = collections.Counter()

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        method = getattr(self.system, name, None)
        if method is None or name.startswith("evaluation_"):
            raise ValueError(f"no tool named {name!r}")
        return method(**arguments)


@dataclass
class Unit(Domain):
    """One SOPBench variant as the runner's domain: the hooks override SOP-Bench's."""

    checkout: Path = field(default=Path("."))
    cases: list[dict[str, Any]] = field(default_factory=list, repr=False)
    defaults: tuple[Any, Any, Any] = field(default=(None, None, None), repr=False)
    group: str | None = None
    bare_tool_calls: bool = True

    def toolbox(self) -> None:
        return None  # every episode builds its own environment

    def _case(self, task: Task) -> dict[str, Any]:
        return self.cases[int(task.id.rsplit("-", 1)[1])]

    def _is_case(self, task: Task) -> bool:
        return task.id.startswith(self.name + "-")

    def task_text(self, task: Task) -> str:
        """The case's request as SOPBench writes it; for an invented task, such as a card's
        fitting probe (D41), its fields as a request."""
        if self._is_case(task):
            return self._case(task)["user_prompt"] + ENDING
        return "\n".join(f"{k}: {v}" for k, v in task.inputs.items()) + ENDING

    def episode_env(self, toolbox: Any, task: Task) -> Env:
        task_module, _ = _modules(self.checkout)
        innate, default_dep_full, default_descr = self.defaults
        system, _user, _assistant, _info = task_module.task_initializer(
            unit_domain(self.name),
            self._case(task),
            innate,
            default_dep_full,
            default_descr,
            None,
            ENV_MODE,
            False,
            DESCRIPTION_FORMAT,
        )
        return Env(system)

    def judge(self, task: Task, calls, env: Env, final: Any) -> dict[str, Any]:
        _, evaluator = _modules(self.checkout)
        func_calls = [
            {
                "tool_name": c["name"],
                "arguments": c["arguments"] if isinstance(c["arguments"], dict) else {},
                "content": c["result"],
            }
            for c in calls
        ]
        evaluation = evaluator.evaluator_function_directed_graph(
            unit_domain(self.name),
            self._case(task),
            [{"sender": "agent"}] * (2 + len(calls)),
            func_calls,
            {"final_database": env.system.evaluation_get_database()},
            DEFAULT_CONSTRAINT_OPTION,
        )
        outcome = SUCCEED if evaluation.get("action_successfully_called") else REFUSE
        return {
            "final": {OUTCOME_FIELD: outcome},
            "passed": bool(evaluation["success"]),
            "lenient": bool(
                evaluation.get("action_called_correctly") and evaluation.get("database_match")
            ),
            "judge": {k: v for k, v in evaluation.items() if isinstance(v, bool | int | str)},
        }


def load_unit(checkout: Path, name: str, exclude=()) -> Unit:
    """The unit `name` from `checkout`: its procedure text as SOPBench renders it for its cases,
    the domain's tools and instructions, and its cases. `exclude` is accepted for the runner's
    signature and must be empty: a case's inputs are its request."""
    if exclude:
        raise DomainError(f"{name}: SOPBench cases have no input columns to exclude")
    domain = unit_domain(name)
    if domain not in DOMAINS:
        raise DomainError(f"{name}: no SOPBench domain {domain!r}")
    cases = variants(checkout, domain).get(name)
    if not cases:
        raise DomainError(f"{name}: no such unit in {checkout}")
    task_module, _ = _modules(checkout)
    defaults = _defaults(checkout, domain)
    innate, default_dep_full, default_descr = defaults
    first = cases[0]
    sop = task_module.gather_dependency_instructions(
        domain,
        copy.deepcopy(default_descr),
        first["user_goal"],
        first["constraints_original"],
        first["constraint_parameters"],
        None,
        False,
        DESCRIPTION_FORMAT,
    )
    _system, _user, assistant, _info = task_module.task_initializer(
        domain,
        first,
        innate,
        default_dep_full,
        default_descr,
        None,
        ENV_MODE,
        False,
        DESCRIPTION_FORMAT,
    )
    base = task_module.create_assistant(domain, False, ENV_MODE, None, None)["instructions"]
    tools = [
        {
            "name": t["function"]["name"],
            "description": t["function"].get("description", ""),
            "parameters": t["function"].get("parameters", {}),
        }
        for t in assistant["tools"]
    ]
    rows = [
        {
            "request": c["user_prompt"],
            OUTCOME_FIELD: SUCCEED if c["action_should_succeed"] else REFUSE,
        }
        for c in cases
    ]
    return Unit(
        name=name,
        path=Path(checkout) / DATA_SUBDIR / f"{domain}_tasks.json",
        sop=sop,
        tools=tools,
        input_columns=["request"],
        output_columns=[OUTCOME_FIELD],
        rows=rows,
        checkout=Path(checkout),
        cases=cases,
        defaults=defaults,
        group=domain,
        system_text=base,
    )


__all__ = [
    "DATA_SUBDIR",
    "DOMAINS",
    "REPOSITORY",
    "Env",
    "Unit",
    "list_units",
    "load_unit",
    "unit_domain",
    "variants",
]
