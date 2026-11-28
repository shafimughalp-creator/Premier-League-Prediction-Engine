"""Live DATA loader and results-page tests with mocked stores.

Every test builds its own store files inside ``tmp_path`` and points the
loader at them, so the suite is deterministic and never touches the real
``data/`` artifacts. Covers the integration requirements: latest fixtures
displayed, probabilities matching production outputs, matchweek selection,
aggregates, freshness, missing-data resilience and cache invalidation.
"""
from __future__ import annotations

import json

import pytest

import data as data_module
import render


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@pytest.fixture
def stores(tmp_path, monkeypatch):
    """Point every loader constant at an isolated directory."""
    paths = {
        "RESULTS_JSON": tmp_path / "results.json",
        "PREDICTIONS_JSON": tmp_path / "predictions.json",
        "MATCHWEEKS_JSON": tmp_path / "matchweeks.json",
        "FRESHNESS_JSON": tmp_path / "freshness.json",
        "MATCHES_CSV": tmp_path / "matches.csv",
        "SYNC_STATE_JSON": tmp_path / "sync_state.json",
        "FIXTURES_CSV": tmp_path / "upcoming.csv",
        "PIPELINE_STATE_JSON": tmp_path / "pipeline_state.json",
        "SNAPSHOTS_JSON": tmp_path / "snapshots.json",
    }
    for name, path in paths.items():
        monkeypatch.setattr(data_module, name, path)
    # Keep fingerprint scope aligned with loader stores for deterministic refresh.
    monkeypatch.setattr(data_module, "_STORES", tuple(paths.values()))
    # Default authoritative stores (empty) so freshness derivation is isolated
    # and only overrides stored freshness when explicitly provided by a test.
    # Shape matches data._fixture_rows_authoritative expectations.
    sync_ok = {"ok": True, "status": "ok", "finished_at": "2099-01-01T00:00:00+00:00"}
    paths["SYNC_STATE_JSON"].write_text(json.dumps({"ok": True, "failed": False, "partial": False, "status": "ok", "finished_at": "2099-01-01T00:00:00+00:00", "last_run": sync_ok}), encoding="utf-8")
    paths["PIPELINE_STATE_JSON"].write_text("{}", encoding="utf-8")
    paths["SNAPSHOTS_JSON"].write_text("{}", encoding="utf-8")
    monkeypatch.setenv("EPL_FIXTURE_MAX_AGE_HOURS", "999999")
    # Tests use fixed historical fixture dates; pin "now" so upcoming() selects them.
    import pandas as pd
    from src.data import fixture_sync
    _real_upcoming = fixture_sync.upcoming
    def _upcoming_pinned(*args, **kwargs):
        kwargs.setdefault("now_london", pd.Timestamp("2026-11-20 12:00:00"))
        return _real_upcoming(*args, **kwargs)
    monkeypatch.setattr(fixture_sync, "upcoming", _upcoming_pinned)
    data_module._last_fingerprint = None
    data_module._last_built_at = 0.0
    data_module.DATA.clear()
    yield tmp_path
    data_module._last_fingerprint = None
    data_module._last_built_at = 0.0
    data_module.DATA.clear()


def _build():
    """Rebuild DATA from the mocked stores and return it.

    Compatibility: if predictions exist but no fixture store rows, seed a minimal
    authoritative upcoming.csv so tests exercise the current store-authoritative
    architecture.
    """
    pred_path = data_module.PREDICTIONS_JSON
    fix_path = data_module.FIXTURES_CSV
    try:
        preds = json.loads(pred_path.read_text(encoding="utf-8")).get("fixtures", []) if pred_path.exists() else []
    except Exception:
        preds = []
    # No auto-seeding: tests must create authoritative fixture store explicitly.
    # Prediction-only fallback is not allowed by Phase 3 fail-closed architecture.
    data_module.refresh(ttl_seconds=0.0)
    return data_module.DATA


def _prediction(fixture_id: str, home: str, away: str, date: str = "2026-11-21",
                ph: float = 0.5, pd_: float = 0.3, pa: float = 0.2,
                predicted: str = "H", matchweek: int = 11) -> dict:
    return {
        "fixture_id": fixture_id,
        "match_id": f"{date}_{home}_{away}",
        "date": date,
        "time": "15:00",
        "home_team": home,
        "away_team": away,
        "prob_home": ph,
        "prob_draw": pd_,
        "prob_away": pa,
        "predicted": predicted,
        "model_version": "test-model-001",
        "model_variant": "no_odds",
        "matchweek": matchweek,
        "season": "2026/27",
        "status": "scheduled",
    }


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def _result(fixture_id: str, home: str, away: str, gh: int, ga: int,
            matchweek: int = 11, date: str = "2026-11-21") -> dict:
    return {
        "fixture_id": fixture_id,
        "season_code": "2627",
        "season": "2026/27",
        "matchweek": matchweek,
        "date": date,
        "time": "15:00",
        "home_team": home,
        "away_team": away,
        "goals_home": gh,
        "goals_away": ga,
        "actual_outcome": "H" if gh > ga else "D" if gh == ga else "A",
        "status": "completed",
        "source": "football-data",
        "first_synced_at": "2026-11-22T00:00:00+00:00",
        "last_synced_at": "2026-11-22T00:00:00+00:00",
        "corrections": [],
    }


# --------------------------------------------------------------------------
# Fixtures display and probabilities
# --------------------------------------------------------------------------
def test_latest_fixtures_come_from_predictions(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
        _prediction("2627:Hull:Everton", "Hull", "Everton", date="2026-11-22"),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [
        {"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"test","match_id":"2026-11-21_Arsenal_Chelsea"},
        {"fixture_id":"2627:Hull:Everton","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-22","time":"15:00","timezone":"Europe/London","home_team":"Hull","away_team":"Everton","status":"scheduled","source":"test","match_id":"2026-11-22_Hull_Everton"},
    ])
    fresh = _build()
    assert [f["home"] for f in fresh["fixtures"]] == ["Arsenal", "Hull"]
    assert fresh["fixtures"][0]["id"] == "2026-11-21_Arsenal_Chelsea"
    assert fresh["meta"]["matchweek"] == 11


def test_chances_are_production_outputs_summing_to_100(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea",
                    ph=0.4895351540432115, pd_=0.2742383809557038,
                    pa=0.2362264650010846),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [
        {"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"test","match_id":"2026-11-21_Arsenal_Chelsea"},
    ])
    chances = _build()["fixtures"][0]["chances"]
    # The approved prototype's rounding for these exact production values.
    assert (chances["home"], chances["draw"], chances["away"]) == (49, 27, 24)
    assert sum(chances.values()) == 100


def test_pick_follows_the_argmax_rule(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Hull:Everton", "Hull", "Everton",
                    ph=0.2, pd_=0.25, pa=0.55, predicted="A"),
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea",
                    ph=0.25, pd_=0.5, pa=0.25, predicted="D"),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [
        {"fixture_id":"2627:Hull:Everton","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Hull","away_team":"Everton","status":"scheduled","source":"test","match_id":"2026-11-21_Hull_Everton"},
        {"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"test","match_id":"2026-11-21_Arsenal_Chelsea"},
    ])
    picks = {f["home"]: f["pick"] for f in _build()["fixtures"]}
    assert picks["Hull"] == "away" and picks["Arsenal"] == "draw"


# --------------------------------------------------------------------------
# Missing-data resilience
# --------------------------------------------------------------------------
def test_empty_stores_never_crash_and_show_honest_empty_states(stores):
    fresh = _build()
    assert fresh["fixtures"] == [] and fresh["table"] == []
    assert fresh["seasonNumbers"]["matchesPlayed"] == 0
    assert fresh["meta"]["dataCutoff"] is None
    # Every page still renders.
    for page in ("overview", "week", "table", "results"):
        html, _ = render.shell(page)
        assert html


def test_results_page_empty_state(stores):
    _build()
    html, _ = render.shell("results")
    assert "No scored predictions yet" in html


# --------------------------------------------------------------------------
# Results, aggregates and freshness
# --------------------------------------------------------------------------
def test_results_page_shows_aggregates_and_verdicts(stores):
    _write(data_module.RESULTS_JSON, {"updated_at": "2026-11-22T00:00:00+00:00",
                                      "results": {
        "2627:Arsenal:Chelsea": _result("2627:Arsenal:Chelsea", "Arsenal", "Chelsea", 2, 0),
        "2627:Hull:Everton": _result("2627:Hull:Everton", "Hull", "Everton", 1, 1),
    }})
    _write(data_module.PREDICTIONS_JSON, {"generated_at": "2026-11-14T06:15:00+00:00", "fixtures": []})
    _write(data_module.MATCHWEEKS_JSON, {"at": "2026-11-22T00:01:00+00:00", "seasons": {"2627": {
        "matchweeks": {"11": {
            "matchweek": 11, "scheduled": 2, "completed": 2, "evaluated": 2,
            "correct": 1, "incorrect": 1, "pending": 0, "missing_prediction": 0,
            "accuracy": 50.0, "coverage": 100.0}},
        "season": {"scheduled": 2, "completed": 2, "evaluated": 2, "correct": 1,
                   "incorrect": 1, "pending": 0, "missing_prediction": 0,
                   "accuracy": 50.0},
    }}})
    _write(data_module.FRESHNESS_JSON, {
        "fixtures": {"last_sync_at": "2026-11-14T05:45:00+00:00"},
        "predictions": {"last_run": "2026-11-14T06:15:00+00:00"},
        "results": {"last_sync_at": "2026-11-22T00:00:00+00:00"},
        "evaluation": {"last_run": "2026-11-22T00:01:00+00:00"},
    })
    # Authoritative stores aligned with Stage L freshness contract (dashboard
    # derives event-specific timestamps from authoritative stores).
    _write(data_module.SYNC_STATE_JSON, {
        "last_run": {"finished_at": "2026-11-14T05:45:00+00:00", "status": "ok", "ok": True},
    })
    _write(data_module.PIPELINE_STATE_JSON, {})
    _write(data_module.SNAPSHOTS_JSON, {})
    fresh = _build()
    assert fresh["performance"]["season"]["accuracy"] == 50.0

    html, _ = render.shell("results")
    assert "Season so far" in html
    assert "Matchweek 11 performance" in html
    assert "1 / 2" in html and "50.0% accuracy" in html
    assert "Data freshness" in html
    assert "2026-11-14 05:45 UTC" in html   # fixture sync freshness (authoritative sync)
    assert "2026-11-14 06:15 UTC" in html   # prediction freshness (authoritative generated_at), distinct
    # Pending and missing-prediction are reported, never folded into accuracy.
    assert "Pending: 0" in html and "No eligible prediction: 0" in html


def test_matchweek_selection_shows_requested_week(stores):
    _write(data_module.MATCHWEEKS_JSON, {"seasons": {"2627": {
        "matchweeks": {
            "10": {"matchweek": 10, "scheduled": 10, "completed": 10,
                   "evaluated": 0, "correct": 0, "incorrect": 0, "pending": 0,
                   "missing_prediction": 10, "accuracy": None, "coverage": 0.0},
            "11": {"matchweek": 11, "scheduled": 10, "completed": 0,
                   "evaluated": 0, "correct": 0, "incorrect": 0, "pending": 10,
                   "missing_prediction": 0, "accuracy": None, "coverage": None},
        },
        "season": {},
    }}})
    fresh = _build()
    assert len(fresh["performance"]["matchweeks"]) == 2

    html, _ = render.shell("results", mw=10)
    assert "Matchweek 10 performance" in html
    assert "No eligible prediction: 10" in html
    # Zero evaluated predictions -> honest em dash, never a 0%.
    assert "0.0% accuracy" not in html


# --------------------------------------------------------------------------
# Cache behaviour
# --------------------------------------------------------------------------
def test_refresh_rebuilds_when_a_store_changes(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea")]})
    _write_fixture_store(data_module.FIXTURES_CSV, [
        {"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"test","match_id":"2026-11-21_Arsenal_Chelsea"},
    ])
    _build()
    assert len(data_module.DATA["fixtures"]) == 1

    # A newly synchronized fixture must appear without a restart.
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
        _prediction("2627:Hull:Everton", "Hull", "Everton")]})
    _write_fixture_store(data_module.FIXTURES_CSV, [
        {"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"test","match_id":"2026-11-21_Arsenal_Chelsea"},
        {"fixture_id":"2627:Hull:Everton","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Hull","away_team":"Everton","status":"scheduled","source":"test","match_id":"2026-11-21_Hull_Everton"},
    ])
    data_module.refresh(ttl_seconds=0.0)
    assert len(data_module.DATA["fixtures"]) == 2
    assert render.DATA["fixtures"][1]["home"] == "Hull", \
        "render's imported binding must see fresh values"


def test_refresh_skips_rebuild_when_nothing_changed(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": []})
    _build()
    first_built = data_module._last_built_at
    data_module.refresh(ttl_seconds=3600)
    assert data_module._last_built_at == first_built


# --------------------------------------------------------------------------
# Structural parity with the approved prototype
# --------------------------------------------------------------------------
def test_meta_and_full_match_prototype_conventions(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea")]})
    _write_fixture_store(data_module.FIXTURES_CSV, [
        {"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"test","match_id":"2026-11-21_Arsenal_Chelsea"},
    ])
    fresh = _build()
    assert fresh["meta"]["season"] == "2026/27"
    assert fresh["meta"]["dateLong"] == "Saturday, 21 November 2026"
    # The prototype expands exactly these two display names.
    assert fresh["full"] == {"Man United": "Manchester United",
                             "Man City": "Manchester City"}


def test_table_and_season_numbers_use_real_results(stores):
    import pandas as pd

    frame = pd.DataFrame([
        {"date": "2026-08-21", "time": "20:00", "season_code": "2627",
         "season": "2026/27", "home_team": "Arsenal", "away_team": "Chelsea",
         "home_goals": 3, "away_goals": 0, "result": "H"},
        {"date": "2026-08-22", "time": "15:00", "season_code": "2627",
         "season": "2026/27", "home_team": "Hull", "away_team": "Everton",
         "home_goals": 1, "away_goals": 1, "result": "D"},
    ])
    frame.to_csv(data_module.MATCHES_CSV, index=False)
    fresh = _build()
    table = {t["team"]: t for t in fresh["table"]}
    assert table["Arsenal"]["played"] == 1 and table["Arsenal"]["points"] == 3
    assert table["Arsenal"]["form"] == ["W"]          # newest first
    assert table["Everton"]["form"] == ["D"]
    sn = fresh["seasonNumbers"]
    assert sn["matchesPlayed"] == 2 and sn["goals"] == 5
    assert sn["goalsPerGame"] == 2.5
    assert sn["homeWins"] == 1 and sn["draws"] == 1 and sn["awayWins"] == 0
    assert sn["bothScored"] == 1                      # the 1-1 draw
    assert sn["cleanSheets"] == 1                     # Arsenal's clean sheet
    assert fresh["meta"]["dataCutoff"] == "2026-08-22"


# --------------------------------------------------------------------------
# Matchweek progression: active / last completed / next are separate keys,
# and confirmed cancellations are reported, never folded into pending.
# --------------------------------------------------------------------------
def test_meta_reports_last_completed_and_next_matchweek_separately(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea", matchweek=11),
        _prediction("2627:Hull:Everton", "Hull", "Everton", date="2026-11-22",
                    matchweek=11),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [
        {"fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea","status":"scheduled","source":"test","match_id":"2026-11-21_Arsenal_Chelsea"},
        {"fixture_id":"2627:Hull:Everton","season_code":"2627","season":"2026/27","matchweek":11,"date":"2026-11-22","time":"15:00","timezone":"Europe/London","home_team":"Hull","away_team":"Everton","status":"scheduled","source":"test","match_id":"2026-11-22_Hull_Everton"},
    ])
    _write(data_module.MATCHWEEKS_JSON, {"seasons": {"2627": {
        "matchweeks": {
            # MW10 fully completed.
            "10": {"matchweek": 10, "scheduled": 10, "completed": 10,
                   "evaluated": 10, "correct": 6, "incorrect": 4, "pending": 0,
                   "missing_prediction": 0, "accuracy": 60.0, "coverage": 100.0},
            # MW11 in progress: still outstanding fixtures.
            "11": {"matchweek": 11, "scheduled": 10, "completed": 2,
                   "evaluated": 2, "correct": 1, "incorrect": 1, "pending": 8,
                   "missing_prediction": 0, "accuracy": 50.0, "coverage": 100.0},
            # MW12 published, not started.
            "12": {"matchweek": 12, "scheduled": 10, "completed": 0,
                   "evaluated": 0, "correct": 0, "incorrect": 0, "pending": 10,
                   "missing_prediction": 0, "accuracy": None, "coverage": None},
        },
        "season": {},
    }}})
    fresh = _build()

    assert fresh["meta"]["matchweek"] == 11               # active: still to play
    assert fresh["meta"]["lastCompletedMatchweek"] == 10  # fully completed
    assert fresh["meta"]["nextMatchweek"] == 12           # next with upcoming


def test_results_page_reports_confirmed_cancellations(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": []})
    _write(data_module.MATCHWEEKS_JSON, {"seasons": {"2627": {
        "matchweeks": {
            "11": {"matchweek": 11, "scheduled": 9, "completed": 9,
                   "evaluated": 9, "correct": 5, "incorrect": 4, "pending": 0,
                   "cancelled": 1, "missing_prediction": 0, "accuracy": 55.56,
                   "coverage": 100.0},
            "12": {"matchweek": 12, "scheduled": 10, "completed": 0,
                   "evaluated": 0, "correct": 0, "incorrect": 0, "pending": 10,
                   "cancelled": 0, "missing_prediction": 0, "accuracy": None,
                   "coverage": None},
        },
        "season": {"cancelled": 1},
    }}})
    _build()
    html, _ = render.shell("results", mw=11)
    assert "Cancelled: 1" in html
    assert "Pending: 0" in html

    # A week without cancellations shows no cancelled entry at all.
    html, _ = render.shell("results", mw=12)
    assert "Cancelled" not in html


# --------------------------------------------------------------------------
# Synchronized fixture store merge (root dashboard)
# --------------------------------------------------------------------------
def _write_fixture_store(path, rows):
    import pandas as pd
    cols = [
        "fixture_id","season_code","season","matchweek","round","date","time","timezone",
        "home_team","away_team","status","source","match_id"
    ]
    frame = pd.DataFrame(rows)
    for c in cols:
        if c not in frame.columns:
            frame[c] = None
    frame[cols].to_csv(path, index=False)


def test_fixture_with_prediction_displays_both(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    assert len(fresh["fixtures"]) == 1
    f = fresh["fixtures"][0]
    assert f["home"] == "Arsenal"
    assert f["predictionPending"] is False
    assert f["chances"] is not None
    assert sum(f["chances"].values()) == 100
    assert f["pick"] in {"home", "draw", "away"}


def test_new_synchronized_fixture_without_prediction_is_pending(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [
        {
            "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
            "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
            "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
            "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
        },
        {
            "fixture_id": "2627:Hull:Everton", "season_code": "2627", "season": "2026/27",
            "matchweek": 11, "date": "2026-11-22", "time": "15:00", "timezone": "Europe/London",
            "home_team": "Hull", "away_team": "Everton", "status": "scheduled",
            "source": "test", "match_id": "2026-11-22_Hull_Everton",
        },
    ])
    fresh = _build()
    assert len(fresh["fixtures"]) == 2
    by_id = {f["fixtureId"]: f for f in fresh["fixtures"]}
    assert by_id["2627:Hull:Everton"]["predictionPending"] is True
    assert by_id["2627:Hull:Everton"]["chances"] is None
    assert by_id["2627:Hull:Everton"]["pick"] is None
    assert by_id["2627:Hull:Everton"]["modelVersion"] is None
    html, _ = render.shell("week")  # must not crash when prediction missing
    assert "Hull" in html
    assert "Everton" in html
    assert "Prediction pending" not in html  # D6: no new pending message/badge


def test_missing_prediction_does_not_fabricate_probabilities_or_pick(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": []})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    f = fresh["fixtures"][0]
    assert f["predictionPending"] is True
    assert f["chances"] is None
    assert f["pick"] is None
    assert f["modelVersion"] is None
    assert f["time"] == "TBC"  # no 15:00 fabrication
    html, _ = render.shell("week")  # must not crash when prediction missing
    assert "Prediction pending" not in html  # D6: no new pending message/badge
    assert "49%" not in html  # no fabricated chance
    assert "Arsenal" in html and "Chelsea" in html


def test_no_duplicate_fixture_cards_when_store_and_predictions_overlap(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    ids = [f["fixtureId"] for f in fresh["fixtures"]]
    assert ids.count("2627:Arsenal:Chelsea") == 1


def test_fixture_store_fingerprint_triggers_refresh(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": []})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    _build()
    assert len(data_module.DATA["fixtures"]) == 1

    _write_fixture_store(data_module.FIXTURES_CSV, [
        {
            "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
            "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
            "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
            "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
        },
        {
            "fixture_id": "2627:Hull:Everton", "season_code": "2627", "season": "2026/27",
            "matchweek": 11, "date": "2026-11-22", "time": "15:00", "timezone": "Europe/London",
            "home_team": "Hull", "away_team": "Everton", "status": "scheduled",
            "source": "test", "match_id": "2026-11-22_Hull_Everton",
        },
    ])
    data_module.refresh(ttl_seconds=0.0)
    assert len(data_module.DATA["fixtures"]) == 2


def test_missing_fixture_store_fails_closed_without_prediction_fallback(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
    ]})
    # No fixture store file written: authoritative store missing => fail closed.
    # Predictions must not fabricate current fixture membership.
    fresh = _build()
    assert fresh["fixtures"] == []
    assert fresh["meta"]["fixturesCurrent"] is False


def test_existing_prediction_information_continues_to_display(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea",
                    ph=0.4895351540432115, pd_=0.2742383809557038, pa=0.2362264650010846),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    f = fresh["fixtures"][0]
    assert (f["chances"]["home"], f["chances"]["draw"], f["chances"]["away"]) == (49, 27, 24)
    assert f["modelVersion"] == "test-model-001"

def test_readable_store_excludes_stale_prediction_for_removed_fixture(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
        _prediction("2627:Hull:Everton", "Hull", "Everton", date="2026-11-22"),
        _prediction("2627:Burnley:Leeds", "Burnley", "Leeds", date="2026-11-23"),
    ]})
    # Authoritative readable store contains only A and B; C removed/cancelled from upcoming set.
    _write_fixture_store(data_module.FIXTURES_CSV, [
        {
            "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
            "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
            "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
            "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
        },
        {
            "fixture_id": "2627:Hull:Everton", "season_code": "2627", "season": "2026/27",
            "matchweek": 11, "date": "2026-11-22", "time": "15:00", "timezone": "Europe/London",
            "home_team": "Hull", "away_team": "Everton", "status": "scheduled",
            "source": "test", "match_id": "2026-11-22_Hull_Everton",
        },
    ])
    fresh = _build()
    ids = {f["fixtureId"] for f in fresh["fixtures"]}
    assert ids == {"2627:Arsenal:Chelsea", "2627:Hull:Everton"}
    assert "2627:Burnley:Leeds" not in ids


def test_readable_empty_store_does_not_allow_prediction_only_fallback(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
    ]})
    # Readable but empty upcoming store (headers only).
    data_module.FIXTURES_CSV.write_text(
        "fixture_id,season_code,season,matchweek,round,date,time,timezone,home_team,away_team,status,source,match_id\n",
        encoding="utf-8",
    )
    fresh = _build()
    assert fresh["fixtures"] == []


def test_unreadable_store_fails_closed_without_prediction_fallback(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
    ]})
    # Make store path unreadable as CSV by creating a directory at the file path.
    data_module.FIXTURES_CSV.mkdir(parents=True, exist_ok=True)
    fresh = _build()
    assert fresh["fixtures"] == []
    assert fresh["meta"]["fixturesCurrent"] is False


def test_match_id_match_does_not_duplicate_when_prediction_fixture_id_differs(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        {
            **_prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
            "fixture_id": "2627:Arsenal:Chelsea-OLD",
        }
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    assert len(fresh["fixtures"]) == 1
    f = fresh["fixtures"][0]
    assert f["fixtureId"] == "2627:Arsenal:Chelsea"
    assert f["predictionPending"] is False


def test_both_identifiers_accounted_for_during_dedup(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
        {
            **_prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
            "fixture_id": "",  # same fixture, only match_id
        },
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    assert len(fresh["fixtures"]) == 1
    assert fresh["fixtures"][0]["fixtureId"] == "2627:Arsenal:Chelsea"


def test_unknown_store_kickoff_remains_tbc_even_if_prediction_has_time(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea"),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    f = fresh["fixtures"][0]
    assert f["time"] == "TBC"
    assert f["predictionPending"] is False
    assert f["chances"] is not None

# --------------------------------------------------------------------------
# Phase 3.14.10: missing/invalid prediction render safety (D6-compatible)
# --------------------------------------------------------------------------
def test_missing_prediction_fixture_renders_without_crash_and_no_fabrication(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": []})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "15:00", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    assert len(fresh["fixtures"]) == 1
    f = fresh["fixtures"][0]
    assert f["predictionPending"] is True
    assert f["chances"] is None
    assert f["pick"] is None
    assert f["modelVersion"] is None
    html, _ = render.shell("week")
    assert "Arsenal" in html and "Chelsea" in html
    assert "Prediction pending" not in html
    assert 'data-suf="%"' not in html  # no fabricated/invalid chance bar rendered


def test_invalid_prediction_shape_does_not_crash_or_fabricate(stores):
    # Simulate malformed chances/pick reaching render layer; render must be safe.
    data_module.DATA.clear()
    data_module.DATA.update({
        "fixtures": [{
            "id": "2026-11-21_Arsenal_Chelsea", "fixtureId": "2627:Arsenal:Chelsea",
            "date": "2026-11-21", "time": "15:00", "home": "Arsenal", "away": "Chelsea",
            "homeShort": "ARS", "awayShort": "CHE", "pick": None, "chances": {},
            "predictionPending": True, "modelVersion": None, "rates": {}, "meetings": [],
        }],
        "results": [], "weeks": [],
        "table": [
            {"team": "Arsenal", "short": "ARS", "position": 1, "played": 0, "won": 0, "drawn": 0, "lost": 0, "gf": 0, "ga": 0, "gd": 0, "points": 0, "form": []},
            {"team": "Chelsea", "short": "CHE", "position": 2, "played": 0, "won": 0, "drawn": 0, "lost": 0, "gf": 0, "ga": 0, "gd": 0, "points": 0, "form": []},
        ],
        "teamStats": {},
        "meta": {"matchweek": 11, "season": "2026/27", "dateLong": "Sat 21 Nov 2026",
                 "kickoff": "15:00", "generatedAt": None, "updatedAt": None, "dataCutoff": None,
                 "asOfUtc": None, "modelVersion": None, "fixturesCurrent": True, "fixturesStatus": "ok", "syncStatus": "ok"},
        "seasonNumbers": {"matchesPlayed": 0, "totalGoals": 0, "homeWins": 0, "draws": 0, "awayWins": 0, "homeWinRate": 0.0, "goalsPerMatch": 0.0},
    })
    html, _ = render.shell("week")
    assert "Arsenal" in html and "Chelsea" in html
    assert "Prediction pending" not in html
    assert 'data-suf="%"' not in html  # no fabricated chance bar

    # also malformed non-dict chances
    data_module.DATA["fixtures"][0]["chances"] = {"home": 50}
    data_module.DATA["fixtures"][0]["pick"] = "bogus"
    html2, _ = render.shell("week")
    assert "Arsenal" in html2 and "Chelsea" in html2
    assert "Prediction pending" not in html2


def test_valid_predictions_still_render_normally_after_safety_fix(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": [
        _prediction("2627:Arsenal:Chelsea", "Arsenal", "Chelsea", ph=0.49, pd_=0.27, pa=0.24, predicted="H"),
    ]})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id":"2627:Arsenal:Chelsea","season_code":"2627","season":"2026/27","matchweek":11,
        "date":"2026-11-21","time":"15:00","timezone":"Europe/London","home_team":"Arsenal","away_team":"Chelsea",
        "status":"scheduled","source":"test","match_id":"2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    f = fresh["fixtures"][0]
    assert f["predictionPending"] is False
    assert f["pick"] == "home"
    assert f["chances"]["home"] == 49 and f["chances"]["draw"] == 27 and f["chances"]["away"] == 24
    html, _ = render.shell("week")
    assert "49%" in html and "27%" in html and "24%" in html
    assert "Home win" in html

def test_missing_prediction_with_tbc_kickoff_renders_safely(stores):
    _write(data_module.PREDICTIONS_JSON, {"fixtures": []})
    _write_fixture_store(data_module.FIXTURES_CSV, [{
        "fixture_id": "2627:Arsenal:Chelsea", "season_code": "2627", "season": "2026/27",
        "matchweek": 11, "date": "2026-11-21", "time": "", "timezone": "Europe/London",
        "home_team": "Arsenal", "away_team": "Chelsea", "status": "scheduled",
        "source": "test", "match_id": "2026-11-21_Arsenal_Chelsea",
    }])
    fresh = _build()
    f = fresh["fixtures"][0]
    assert f["time"] == "TBC"
    assert f["predictionPending"] is True
    assert f["chances"] is None and f["pick"] is None
    html, _ = render.shell("week")
    assert "Arsenal" in html and "Chelsea" in html
    assert "TBC" in html
    assert "15:00" not in html  # no fabricated kickoff
