"""Shared pytest hooks.

In CI a skipped test is a failure; on a developer's machine it is a skip. A
test that genuinely cannot run on a hosted runner carries the `gpu` or `live`
marker and is deselected by ci.yml rather than skipped, so the hook exempts
those two markers only.
"""

from __future__ import annotations

import os

import pytest

EXEMPT_MARKERS = ("gpu", "live")

SKIPPED_IN_CI = (
    "Skipped in CI, which counts as a failure "
    "Either fix the prerequisite in ci.yml or mark the test gpu or live. "
    "Reason given: {reason}"
)


def _fail_if_skipped_in_ci(report: pytest.TestReport | pytest.CollectReport, keywords) -> None:
    if not report.skipped or not os.environ.get("CI"):
        return
    if getattr(report, "wasxfail", None) is not None:
        return
    if any(marker in keywords for marker in EXEMPT_MARKERS):
        return
    reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
    report.outcome = "failed"
    report.longrepr = SKIPPED_IN_CI.format(reason=reason)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    outcome = yield
    _fail_if_skipped_in_ci(outcome.get_result(), item.keywords)


@pytest.hookimpl(hookwrapper=True)
def pytest_collectreport(report: pytest.CollectReport):
    # A wrapper so this half runs before pytest's own session handler counts
    # the report as a skip. No keywords are known for a module that failed to
    # collect, so the marker exemption cannot apply: a gpu or live test skips
    # inside its test function, never at import time.
    _fail_if_skipped_in_ci(report, ())
    yield
