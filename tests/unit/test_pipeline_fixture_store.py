"""The prediction pipeline must consume, not re-sync, the published fixtures."""
from __future__ import annotations

import json

import pandas as pd


def test_fixture_stage_reads_published_store_without_mutating_sync_state(
    tmp_path, monkeypatch
):
    from src import config
    from src.data import fixture_sync
    from src.pipeline import stage_fixtures

    state_path = tmp_path / "sync_state.json"
    original = {
        "last_run": {
            "status": "ok",
            "ok": True,
            "finished_at": "2026-12-04T15:21:13+00:00",
            "counts": {"new": 0, "updated": 0, "unchanged": 250},
        },
        "history": [],
    }
    state_path.write_text(json.dumps(original), encoding="utf-8")
    monkeypatch.setattr(config, "FIXTURE_SYNC_STATE", state_path)
    store = pd.DataFrame([{
        "fixture_id": "2627:Arsenal:Chelsea",
        "date": "2026-12-12",
        "time": "15:00",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "matchweek": 15,
        "status": "scheduled",
    }])
    monkeypatch.setattr(fixture_sync, "load_store", lambda path=None: store)
    monkeypatch.setattr(
        fixture_sync, "upcoming",
        lambda **kwargs: store,
    )
    monkeypatch.setattr(
        fixture_sync, "sync_fixtures",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("prediction stage must not run fixture synchronization")
        ),
    )

    pipeline_state = {"steps": []}
    result = stage_fixtures(pipeline_state, pd.DataFrame())

    assert result["ok"] is True
    assert result["read_only"] is True
    assert result["upcoming_rows"] == 1
    assert pipeline_state["fixture_sync"]["status"] == "ok"
    assert json.loads(state_path.read_text(encoding="utf-8")) == original
