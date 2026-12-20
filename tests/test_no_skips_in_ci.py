"""The conftest hook turns a skip into a failure when CI is set, and only then.

Each case runs pytest in a child process against a throwaway directory whose
conftest re-exports the real hooks, so the skip under test cannot itself be
the failure that CI reports.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REAL_CONFTEST = Path(__file__).resolve().parent / "conftest.py"

CONFTEST = (
    "from importlib.util import module_from_spec, spec_from_file_location\n"
    f"_spec = spec_from_file_location('skillpass_conftest', {str(REAL_CONFTEST)!r})\n"
    "_hooks = module_from_spec(_spec)\n"
    "_spec.loader.exec_module(_hooks)\n"
    "pytest_runtest_makereport = _hooks.pytest_runtest_makereport\n"
    "pytest_collectreport = _hooks.pytest_collectreport\n"
)

SKIPPING_TEST = "import pytest\ndef test_it():\n    pytest.skip('no model here')\n"
GPU_TEST = "import pytest\n@pytest.mark.gpu\ndef test_it():\n    pytest.skip('no GPU here')\n"


def run_child(tmp_path: Path, source: str, *, ci: bool) -> tuple[int, str]:
    (tmp_path / "conftest.py").write_text(CONFTEST)
    (tmp_path / "test_child.py").write_text(source)
    env = {k: v for k, v in os.environ.items() if k != "CI"}
    if ci:
        env["CI"] = "true"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr


def test_skip_fails_in_ci(tmp_path: Path) -> None:
    code, output = run_child(tmp_path, SKIPPING_TEST, ci=True)
    assert code != 0
    assert "Skipped in CI, which counts as a failure" in output
    assert "no model here" in output


def test_skip_is_a_skip_outside_ci(tmp_path: Path) -> None:
    code, output = run_child(tmp_path, SKIPPING_TEST, ci=False)
    assert code == 0
    assert "1 skipped" in output


def test_gpu_marker_may_skip_in_ci(tmp_path: Path) -> None:
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    gpu: needs a GPU\n")
    code, output = run_child(tmp_path, GPU_TEST, ci=True)
    assert code == 0
    assert "1 skipped" in output


@pytest.mark.parametrize("marker", ["gpu", "live"])
def test_markers_are_registered(marker: str, pytestconfig: pytest.Config) -> None:
    registered = {line.split(":")[0] for line in pytestconfig.getini("markers")}
    assert marker in registered
