import pandas as pd
import json
from pathlib import Path
import data


def test_build_handles_completed_without_id_key(tmp_path, monkeypatch):
    # Regression: data.build crashed with KeyError 'id' when completed records lacked 'id'.
    monkeypatch.setattr(data, "MATCHES_CSV", tmp_path/"matches.csv")
    monkeypatch.setattr(data, "PREDICTIONS_JSON", tmp_path/"predictions.json")
    monkeypatch.setattr(data, "MATCHWEEKS_JSON", tmp_path/"matchweeks.json")
    monkeypatch.setattr(data, "FRESHNESS_JSON", tmp_path/"freshness.json")
    monkeypatch.setattr(data, "SYNC_STATE_JSON", tmp_path/"sync_state.json")
    monkeypatch.setattr(data, "FIXTURES_CSV", tmp_path/"upcoming.csv")
    monkeypatch.setattr(data, "RESULTS_JSON", tmp_path/"results.json")
    pd.DataFrame([{"date":"2026-08-15","home_team":"Arsenal","away_team":"Chelsea","home_goals":2,"away_goals":1,"season_code":"2627","season":"2026/27","result":"H"}]).to_csv(tmp_path/"matches.csv", index=False)
    (tmp_path/"predictions.json").write_text(json.dumps({"fixtures":[{"match_id":"2026-08-15_Arsenal_Chelsea","home_team":"Arsenal","away_team":"Chelsea","date":"2026-08-15","predicted":"H","prob_home":0.5,"prob_draw":0.3,"prob_away":0.2}]}), encoding="utf-8")
    (tmp_path/"sync_state.json").write_text(json.dumps({"last_run":{"ok":False,"status":"failed","finished_at":"2026-11-27T00:00:00+00:00"}}), encoding="utf-8")
    d = data.build()
    assert isinstance(d, dict)
    assert "results" in d
    assert d["meta"]["fixturesCurrent"] is False


def test_fail_closed_data_has_safe_shape(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "FRESHNESS_JSON", tmp_path/"freshness.json")
    d = data._fail_closed_data("refresh_failed")
    assert d["meta"]["fixturesCurrent"] is False
    assert d["meta"]["fixturesStatus"] == "refresh_failed"
    sn = d["seasonNumbers"]
    assert sn["matchesPlayed"] == 0
    assert sn["goals"] == 0
    assert "goalsPerGame" in sn and "homeWins" in sn
    assert d["fixtures"] == []
    assert isinstance(d["table"], list)


def test_stale_sync_is_not_current(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "MATCHES_CSV", tmp_path/"matches.csv")
    monkeypatch.setattr(data, "PREDICTIONS_JSON", tmp_path/"predictions.json")
    monkeypatch.setattr(data, "MATCHWEEKS_JSON", tmp_path/"matchweeks.json")
    monkeypatch.setattr(data, "FRESHNESS_JSON", tmp_path/"freshness.json")
    monkeypatch.setattr(data, "SYNC_STATE_JSON", tmp_path/"sync_state.json")
    monkeypatch.setattr(data, "FIXTURES_CSV", tmp_path/"upcoming.csv")
    monkeypatch.setattr(data, "RESULTS_JSON", tmp_path/"results.json")
    pd.DataFrame([{"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":12,"round":"Matchday 12","date":"2026-11-28","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"x","match_id":"2026-11-28_Arsenal_Chelsea"}]).to_csv(tmp_path/"upcoming.csv", index=False)
    (tmp_path/"sync_state.json").write_text(json.dumps({"last_run":{"ok":True,"status":"ok","finished_at":"2026-11-01T00:00:00+00:00"}}), encoding="utf-8")
    d = data.build()
    assert d["meta"]["fixturesCurrent"] is False
    assert d["meta"]["fixturesStatus"] == "sync_stale"
    assert d["fixtures"] == []
