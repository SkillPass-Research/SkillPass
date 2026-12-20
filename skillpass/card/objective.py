"""The objective (ARCHITECTURE.md §5.1 step 3, §5.2, D27, D29): the relative hidden-state match
after block `k` under the probes, plus the hinge that keeps every vector nearer to the decoy's
token than to its own by a share of its nearest-neighbour margin. The hinge is `numpy`-testable;
the match needs the model and is computed by `optimise`."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from skillpass.eval.registry import PROBES
from skillpass.eval.suite import Skill


def hinge(
    vectors: np.ndarray,
    originals: np.ndarray,
    decoys: np.ndarray,
    margins: np.ndarray,
    hinge_margin: float,
) -> np.ndarray:
    """Per vector: `max(0, ‖v − decoy‖ − ‖v − original‖ + m·margin) / margin`.

    Zero when the vector is nearer to the decoy's token than to its own by
    at least `m` margins; positive otherwise. All arrays are `(s, d)` except
    `margins`, `(s,)`.
    """
    to_decoy = np.linalg.norm(vectors - decoys, axis=1)
    to_original = np.linalg.norm(vectors - originals, axis=1)
    return np.maximum(0.0, to_decoy - to_original + hinge_margin * margins) / margins


def check_probes(probes: Sequence[str], skills: Sequence[Skill]) -> None:
    """Refuse a probe that is any suite task's text (D29)."""
    tasks = {task.text.strip() for skill in skills for task in skill.tasks}
    for probe in probes:
        if probe.strip() in tasks:
            raise ValueError(f"a probe is a suite task: {probe!r}")


def default_probes() -> tuple[str, ...]:
    return PROBES
