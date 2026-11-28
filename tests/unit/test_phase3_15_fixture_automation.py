"""Phase 3.15 - end-to-end fixture automation diagnosis/repair tests.

Controlled, deterministic tests (no network). Covers provider fetch fail-closed
behavior, workflow publication allowlist, and the required Problem 3 scenarios.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.data import fixture_providers, fixture_sync


NOW = "2026-11-13T00:00:00+00:00"
NOW_LONDON = pd.Timestamp("2026-11-20 12:00")
CUTOFF = pd.Timestamp("2026-11-08")


def _matches() -> pd.DataFrame:
    rows = [
        ("2026-10-03", "Arsenal", "Chelsea"),
        ("2026-10-03", "Liverpool", "Man City"),
        ("2026-10-10", "Hull", "Everton"),
        ("2026-10-17", "Tottenham", "Newcastle"),
        ("2026-10-24", "Crystal Palace", "Nott'm Forest"),
        ("2026-10-31", "Aston Villa", "Sunderland"),
        ("2026-11-01", "Fulham", "Leeds"),
        ("2026-11-07", "Ipswich", "Coventry"),
        ("2026-11-08", "Man United", "Bournemouth"),
        ("2026-11-08", "Brighton", "Brentford"),
    ]
    frame = pd.DataFrame(rows, columns=["date", "home_team", "away_team"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame["season_code"] = "2627"
    return frame


def _fixture(team1="Arsenal FC", team2="Liverpool FC", date="2026-11-21", time="15:00",
             round_="Matchday 11", **extra):
    row = {"round": round_, "date": date, "time": time, "team1": team1, "team2": team2}
    row.update(extra)
    return row


def _v4_match(match: dict, idx: int = 1) -> dict:
    status = str(match.get("status", "")).strip().upper()
    if not status:
        status = "POSTPONED" if not match.get("date") else "SCHEDULED"
    if status == "CANCELED":
        status = "CANCELLED"
    utc_date = None
    if match.get("date"):
        t = match.get("time")
        if t is None or str(t).strip().lower() in {"", "nan", "none", "nat", "tbc", "tbd"}:
            utc_date = f"{match['date']}T00:00:00Z" if str(match.get("time_unknown_utc_midnight")) == "1" else None
        else:
            try:
                hh, mm = str(t).split(":")[:2]
                utc_date = f"{match['date']}T{int(hh):02d}:{int(mm):02d}:00Z"
            except Exception:
                utc_date = f"{match['date']}T15:00:00Z"
    round_ = match.get("round")
    matchday = None
    if isinstance(round_, str):
        import re
        m = re.search(r"(\d+)", round_)
        if m:
            matchday = int(m.group(1))
    payload = {
        "id": match.get("id", 900000 + idx),
        "status": status,
        "utcDate": utc_date,
        "matchday": matchday,
        "stage": round_,
        "homeTeam": {"name": match.get("team1")},
        "awayTeam": {"name": match.get("team2")},
        "season": {"startDate": "2026-08-01", "endDate": "2027-05-31"},
    }
    return payload


def _write_v4(raw: Path, matches: list[dict], *, result_set_count: int | None = None):
    raw.mkdir(parents=True, exist_ok=True)
    v4_matches = [_v4_match(m, i + 1) for i, m in enumerate(matches)]
    payload = {
        "competition": {"code": "PL"},
        "filters": {"season": "2026"},
        "resultSet": {
            "count": len(v4_matches) if result_set_count is None else result_set_count,
            "first": "2026-08-14",
            "last": "2027-05-30",
            "played": 0,
        },
        "matches": v4_matches,
    }
    (raw / "football_data_org_PL_2026-27.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _sync(tmp_path: Path, raw: Path, matches=None, now_london=NOW_LONDON):
    return fixture_sync.sync_fixtures(
        fetch=False,
        matches=_matches() if matches is None else matches,
        store_path=tmp_path / "upcoming.csv",
        state_path=tmp_path / "sync_state.json",
        raw_dir=raw,
        now=NOW,
        now_london=now_london,
    )


def _store(tmp_path: Path) -> pd.DataFrame:
    return pd.read_csv(tmp_path / "upcoming.csv", parse_dates=["date"])


# ---------------------------------------------------------------------------
# Problem 1 - provider fetch fail-closed (no silent stale cache on live fetch)
# ---------------------------------------------------------------------------

def test_v4_fetch_missing_token_fails_closed_without_cache(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.delenv("FOOTBALL_DATA_ORG_TOKEN", raising=False)
    result = fixture_providers.fetch_football_data_org_v4(fetch=True, cutoff=CUTOFF, raw_dir=raw, token=None)
    assert result.status == "failed"
    assert result.detail == "missing_api_token"
    assert result.rows == []


def test_v4_fetch_http_error_fails_closed_without_cache(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    # seed cache to prove it is not used
    _write_v4(raw, [_fixture()])
    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "test-token-not-real")

    def _boom(*args, **kwargs):
        raise fixture_providers.ProviderFetchError("network_down")

    monkeypatch.setattr(fixture_providers, "_http_get_json", _boom)
    result = fixture_providers.fetch_football_data_org_v4(fetch=True, cutoff=CUTOFF, raw_dir=raw)
    assert result.status == "failed"
    assert "network_down" in (result.detail or "")
    assert result.rows == []


def test_v4_fetch_rate_limit_fails_closed_without_cache(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_v4(raw, [_fixture()])
    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "test-token-not-real")

    def _boom(*args, **kwargs):
        raise fixture_providers.ProviderRateLimitError("429")

    monkeypatch.setattr(fixture_providers, "_http_get_json", _boom)
    result = fixture_providers.fetch_football_data_org_v4(fetch=True, cutoff=CUTOFF, raw_dir=raw)
    assert result.status == "rate_limited"
    assert result.rows == []


# ---------------------------------------------------------------------------
# Problem 2 - workflow fixture-only publication allowlist
# ---------------------------------------------------------------------------

def test_sync_workflow_stages_only_fixture_allowlist(project_root):
    text = (project_root / ".github/workflows/sync-fixtures.yml").read_text(encoding="utf-8")
    assert 'git add -- "data/fixtures/upcoming.csv"' in text or "git add -- path" in text or 'data/fixtures/upcoming.csv' in text
    assert "data/fixtures/sync_state.json" in text
    assert "unexpected_staged_fixture_publication_file" in text
    assert "No fixture publication changes; nothing to commit." in text
    assert "git diff --cached --quiet" in text
    assert "git push origin \"HEAD:${GITHUB_REF_NAME}\"" in text
    assert "concurrency:" in text
    assert "FOOTBALL_DATA_ORG_TOKEN" in text


# ---------------------------------------------------------------------------
# Problem 3 - required controlled scenarios
# ---------------------------------------------------------------------------

def test_p3_fixture_moves_from_28_to_29_nov(tmp_path):
    raw = tmp_path / "raw"
    _write_v4(raw, [_fixture(date="2026-11-28", time="15:00")])
    first = _sync(tmp_path, raw)
    assert first["ok"] and first["counts"]["new"] == 1

    _write_v4(raw, [_fixture(date="2026-11-29", time="15:00")])
    second = _sync(tmp_path, raw)
    row = _store(tmp_path).iloc[0]
    assert second["ok"]
    assert second["counts"]["updated"] == 1
    assert row["fixture_id"] == "2627:Arsenal:Liverpool"
    assert pd.Timestamp(row["date"]).date().isoformat() == "2026-11-29"
    assert row["status"] in {"scheduled", "rescheduled"}


def test_p3_kickoff_changes_1500_to_1730(tmp_path):
    raw = tmp_path / "raw"
    _write_v4(raw, [_fixture(date="2026-11-28", time="15:00")])
    _sync(tmp_path, raw)
    _write_v4(raw, [_fixture(date="2026-11-28", time="17:30")])
    result = _sync(tmp_path, raw)
    row = _store(tmp_path).iloc[0]
    assert result["ok"]
    assert row["time"] == "17:30"
    assert row["fixture_id"] == "2627:Arsenal:Liverpool"
    assert result["counts"]["updated"] == 1


def test_p3_fixture_becomes_postponed(tmp_path):
    raw = tmp_path / "raw"
    _write_v4(raw, [_fixture(date="2026-11-28", time="15:00")])
    _sync(tmp_path, raw)
    _write_v4(raw, [_fixture(date="2026-11-28", time="15:00", status="POSTPONED")])
    result = _sync(tmp_path, raw)
    row = _store(tmp_path).iloc[0]
    assert row["status"] == "postponed"
    assert result["upcoming_rows"] == 0
    assert result["counts"]["postponed"] >= 1


def test_p3_previously_postponed_receives_new_date(tmp_path):
    raw = tmp_path / "raw"
    _write_v4(raw, [_fixture(date="2026-11-28", time="15:00", status="POSTPONED")])
    _sync(tmp_path, raw)
    _write_v4(raw, [_fixture(date="2026-12-02", time="20:00", status="SCHEDULED")])
    result = _sync(tmp_path, raw)
    row = _store(tmp_path).iloc[0]
    assert result["ok"]
    assert pd.Timestamp(row["date"]).date().isoformat() == "2026-12-02"
    assert row["time"] == "20:00"
    assert row["status"] in {"scheduled", "rescheduled"}
    assert row["fixture_id"] == "2627:Arsenal:Liverpool"


def test_p3_fixture_cancelled(tmp_path):
    raw = tmp_path / "raw"
    _write_v4(raw, [_fixture(date="2026-11-28", time="15:00")])
    _sync(tmp_path, raw)
    _write_v4(raw, [_fixture(date="2026-11-28", time="15:00", status="CANCELLED")])
    result = _sync(tmp_path, raw)
    row = _store(tmp_path).iloc[0]
    assert row["status"] == "cancelled"
    assert result["upcoming_rows"] == 0


def test_p3_unknown_kickoff_time_is_tbc_not_fabricated(tmp_path):
    raw = tmp_path / "raw"
    # Known date, unknown kickoff time: date-only utcDate should be preserved as TBC.
    payload = {
        "competition": {"code": "PL"}, "filters": {"season": "2026"},
        "resultSet": {"count": 1, "first": "2026-08-14", "last": "2027-05-30", "played": 0},
        "matches": [{
            "id": 910001, "status": "SCHEDULED", "utcDate": "2026-11-28", "matchday": 11,
            "homeTeam": {"name": "Arsenal FC"}, "awayTeam": {"name": "Liverpool FC"},
            "season": {"startDate": "2026-08-01", "endDate": "2027-05-31"},
        }],
    }
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "football_data_org_PL_2026-27.json").write_text(json.dumps(payload), encoding="utf-8")
    result = _sync(tmp_path, raw, now_london=pd.Timestamp("2026-11-27 12:00"))
    assert result["ok"] is True
    store = _store(tmp_path)
    assert len(store) == 1
    row = store.iloc[0]
    assert pd.Timestamp(row["date"]).date().isoformat() == "2026-11-28"
    time_val = str(row.get("time") or "").strip().lower()
    assert time_val in {"", "nan", "none", "nat", "tbc", "tbd"}
    assert time_val != "15:00"
    # Dashboard data layer should render as TBC.
    from src.data import fixture_sync as fs
    up = fs.upcoming(store_path=tmp_path / "upcoming.csv", now_london=pd.Timestamp("2026-11-27 12:00"))
    assert len(up) == 1
    up_time = str(up.iloc[0].get("time") or "").strip().lower()
    assert up_time in {"", "nan", "none", "nat"}


def test_p3_unknown_kickoff_no_utcdate_fails_closed_no_fabrication(tmp_path):
    raw = tmp_path / "raw"
    # Missing utcDate for scheduled fixture: fail closed, never fabricate date/time.
    payload = {
        "competition": {"code": "PL"}, "filters": {"season": "2026"},
        "resultSet": {"count": 1, "first": "2026-08-14", "last": "2027-05-30", "played": 0},
        "matches": [{
            "id": 910002, "status": "SCHEDULED", "utcDate": None, "matchday": 11,
            "homeTeam": {"name": "Arsenal FC"}, "awayTeam": {"name": "Liverpool FC"},
            "season": {"startDate": "2026-08-01", "endDate": "2027-05-31"},
        }],
    }
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "football_data_org_PL_2026-27.json").write_text(json.dumps(payload), encoding="utf-8")
    result = _sync(tmp_path, raw)
    # Must not fabricate a scheduled 15:00 fixture.
    if (tmp_path / "upcoming.csv").exists():
        store = pd.read_csv(tmp_path / "upcoming.csv")
        for _, row in store.iterrows():
            assert str(row.get("time") or "").strip() != "15:00"
    assert result["store_changed"] is False or result["counts"]["new"] == 0


def test_p3_duplicate_fixture_ids_rejected(tmp_path):
    raw = tmp_path / "raw"
    payload = {
        "competition": {"code": "PL"}, "filters": {"season": "2026"},
        "resultSet": {"count": 2, "first": "2026-08-14", "last": "2027-05-30", "played": 0},
        "matches": [
            {"id": 920001, "status": "SCHEDULED", "utcDate": "2026-11-28T15:00:00Z", "matchday": 11,
             "homeTeam": {"name": "Arsenal FC"}, "awayTeam": {"name": "Liverpool FC"},
             "season": {"startDate": "2026-08-01", "endDate": "2027-05-31"}},
            {"id": 920001, "status": "SCHEDULED", "utcDate": "2026-11-29T15:00:00Z", "matchday": 11,
             "homeTeam": {"name": "Arsenal FC"}, "awayTeam": {"name": "Liverpool FC"},
             "season": {"startDate": "2026-08-01", "endDate": "2027-05-31"}},
        ],
    }
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "football_data_org_PL_2026-27.json").write_text(json.dumps(payload), encoding="utf-8")
    result = _sync(tmp_path, raw)
    assert result["ok"] is True
    # duplicate provider ID should be rejected; no duplicate row
    store = _store(tmp_path)
    assert len(store) == 1
    assert result["counts"]["rejected"] >= 1


def test_p3_incomplete_fixture_list_fails_closed(tmp_path):
    raw = tmp_path / "raw"
    _write_v4(raw, [_fixture()])
    first = _sync(tmp_path, raw)
    assert first["ok"]
    before = (tmp_path / "upcoming.csv").read_bytes()

    # resultSet says 2 but payload has 1
    _write_v4(raw, [_fixture(team1="Chelsea FC", team2="Man City FC")], result_set_count=2)
    second = _sync(tmp_path, raw)
    assert second["ok"] is False
    assert second["store_changed"] is False
    assert (tmp_path / "upcoming.csv").read_bytes() == before


def test_p3_api_error_preserves_store(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_v4(raw, [_fixture()])
    _sync(tmp_path, raw)
    before = (tmp_path / "upcoming.csv").read_bytes()

    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "test-token-not-real")

    def _boom(*args, **kwargs):
        raise fixture_providers.ProviderFetchError("timeout")

    monkeypatch.setattr(fixture_providers, "_http_get_json", _boom)
    result = fixture_sync.sync_fixtures(
        fetch=True, matches=_matches(), store_path=tmp_path / "upcoming.csv",
        state_path=tmp_path / "sync_state.json", raw_dir=raw, now=NOW, now_london=NOW_LONDON,
    )
    assert result["ok"] is False
    assert result["store_changed"] is False
    assert (tmp_path / "upcoming.csv").read_bytes() == before


def test_p3_recovery_after_previous_failure(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_v4(raw, [_fixture()])
    ok1 = _sync(tmp_path, raw)
    assert ok1["ok"]

    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "test-token-not-real")

    def _boom(*args, **kwargs):
        raise fixture_providers.ProviderFetchError("temporary")

    monkeypatch.setattr(fixture_providers, "_http_get_json", _boom)
    failed = fixture_sync.sync_fixtures(
        fetch=True, matches=_matches(), store_path=tmp_path / "upcoming.csv",
        state_path=tmp_path / "sync_state.json", raw_dir=raw, now=NOW, now_london=NOW_LONDON,
    )
    assert failed["ok"] is False

    # Recovery: next run with good cached payload (fetch=False) succeeds
    _write_v4(raw, [_fixture(date="2026-11-29", time="17:30")])
    recovered = _sync(tmp_path, raw)
    assert recovered["ok"] is True
    row = _store(tmp_path).iloc[0]
    assert pd.Timestamp(row["date"]).date().isoformat() == "2026-11-29"
    assert row["time"] == "17:30"