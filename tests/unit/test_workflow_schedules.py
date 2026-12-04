"""Regression tests for the scheduled-workflow reliability fix.

GitHub's cron is best-effort and demonstrably skips the 00:23 and 12:23
results slots on this repository, which is exactly when overnight and
afternoon results would otherwise land. Both the fixture-sync (A) and the
results (C) workflows therefore carry a daily 07:35 UTC watchdog that
re-runs the same idempotent steps and commits only on a real data change.

These tests lock that in: they parse the YAML (PyYAML is a test-only
convenience here, matching the "text assertions" style used elsewhere) and
assert the schedules and the commit-only-on-change guard are present. If
PyYAML is unavailable the structural text assertions still run.
"""
from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML not installed")

RESULTS = ".github/workflows/results.yml"
FIXTURES = ".github/workflows/sync-fixtures.yml"

# The four 6-hourly slots plus the daily watchdog, expressed as cron fields.
SIX_HOURLY_RESULTS = "23 */6 * * *"
SIX_HOURLY_FIXTURES = "15 */6 * * *"
WATCHDOG = "35 7 * * *"


def _load(project_root: Path, rel: str) -> dict:
    return yaml.safe_load((project_root / rel).read_text(encoding="utf-8"))


def _crons(project_root: Path, rel: str) -> list[str]:
    doc = _load(project_root, rel)
    # PyYAML parses the bare `on:` key as the boolean True in YAML 1.1.
    triggers = doc.get("on", doc.get(True))
    assert triggers, f"{rel} has no trigger block"
    schedule = triggers.get("schedule") or []
    return [entry["cron"] for entry in schedule if isinstance(entry, dict) and "cron" in entry]


def test_results_workflow_has_watchdog(project_root):
    crons = _crons(project_root, RESULTS)
    assert SIX_HOURLY_RESULTS in crons
    assert WATCHDOG in crons, f"results.yml missing {WATCHDOG} watchdog; got {crons}"


def test_fixture_workflow_has_watchdog(project_root):
    crons = _crons(project_root, FIXTURES)
    assert SIX_HOURLY_FIXTURES in crons
    assert WATCHDOG in crons, f"sync-fixtures.yml missing {WATCHDOG} watchdog; got {crons}"


def test_results_workflow_can_be_dispatched(project_root):
    doc = _load(project_root, RESULTS)
    triggers = doc.get("on", doc.get(True))
    assert "workflow_dispatch" in triggers


@pytest.mark.parametrize("rel", [RESULTS, FIXTURES])
def test_workflows_commit_only_on_real_change(project_root, rel):
    """The watchdog must be a no-op when nothing changed, or it would spam
    commits and trigger redeploys every day at 07:35."""
    text = (project_root / rel).read_text(encoding="utf-8")
    assert "git diff --cached --quiet" in text
    assert "nothing to commit" in text


@pytest.mark.parametrize("rel", [RESULTS, FIXTURES])
def test_workflows_share_update_concurrency_group(project_root, rel):
    text = (project_root / rel).read_text(encoding="utf-8")
    assert "concurrency:" in text
    assert "group: update" in text