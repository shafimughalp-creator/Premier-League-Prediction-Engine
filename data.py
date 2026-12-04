"""DATA for the EPL Intelligence match centre — live loader.

Builds the exact structure the approved prototype shipped (same shape, same
formulas) from the automation stores, so the approved design consumes live
production data without a single visual change:

* ``data/results/results.json``      official finals (workflow C, freshest)
* ``data/processed/matches.csv``     all completed matches incl. past seasons
* ``data/predictions.json``          production predictions, next matchweek
* ``data/evaluation/matchweeks.json`` matchweek/season accuracy aggregates
* ``data/evaluation/freshness.json`` last sync timestamps

Chances are the production model's probabilities rounded to whole
percentages with the largest-remainder method so they always sum to 100,
exactly like the prototype. Form, table, head-to-head and the season
numbers use real Premier League results with the prototype's formulas.

Missing stores degrade gracefully: empty fixtures, an honest empty table
and null performance numbers — the app never crashes and never invents
data. ``refresh()`` rebuilds ``DATA`` in place (same object identity) when
any underlying store changes, so reruns show fresh data without a restart.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import pandas as pd

from src import config

ROOT = Path(__file__).resolve().parent
RESULTS_JSON = ROOT / "data" / "results" / "results.json"
PREDICTIONS_JSON = ROOT / "data" / "predictions.json"
MATCHWEEKS_JSON = ROOT / "data" / "evaluation" / "matchweeks.json"
FRESHNESS_JSON = ROOT / "data" / "evaluation" / "freshness.json"
MATCHES_CSV = ROOT / "data" / "processed" / "matches.csv"
SYNC_STATE_JSON = ROOT / "data" / "fixtures" / "sync_state.json"
FIXTURES_CSV = ROOT / "data" / "fixtures" / "upcoming.csv"
PIPELINE_STATE_JSON = ROOT / "data" / "pipeline_state.json"
SNAPSHOTS_JSON = ROOT / "data" / "predictions" / "snapshots.json"
EVALUATIONS_JSON = ROOT / "data" / "evaluation" / "evaluations.json"

SEASON_CODE = config.CURRENT_SEASON
SEASON_LABEL = config.SEASONS[SEASON_CODE]

PICK = {"H": "home", "D": "draw", "A": "away"}


# --------------------------------------------------------------------------
# Club badge identity: primary colour, secondary colour, pattern key.
# --------------------------------------------------------------------------
CLUB = {
    "ARS": ["#ef0107", "#fff", "chev"],
    "BHA": ["#0057b8", "#fff", "v"],
    "MCI": ["#6cabdd", "#1c2c5b", "band"],
    "LIV": ["#c8102e", "#f6eb61", "top"],
    "CHE": ["#034694", "#fff", "cross"],
    "EVE": ["#003399", "#fff", "diag"],
    "BOU": ["#da291c", "#111", "v"],
    "BRE": ["#e30613", "#fff", "v"],
    "LEE": ["#1d428a", "#ffcd00", "h"],
    "AVL": ["#670e36", "#95bfe5", "half"],
    "TOT": ["#132257", "#fff", "chev"],
    "NEW": ["#111", "#fff", "v"],
    "HUL": ["#f5a12d", "#111", "v"],
    "IPS": ["#0044aa", "#fff", "top"],
    "FUL": ["#f2f2f2", "#111", "half"],
    "NFO": ["#dd0000", "#fff", "diag"],
    "COV": ["#2aa3d6", "#1c5b84", "cross"],
    "MUN": ["#da291c", "#fbe122", "chev"],
    "SUN": ["#eb172b", "#fff", "half"],
    "CRY": ["#1b458f", "#c4122e", "v"],
}

# Official badges from the Premier League image host. Coventry has no id and
# always uses the built-in SVG badge.
_BADGE_IDS = {
    "ARS": 3,
    "AVL": 7,
    "BOU": 91,
    "BRE": 94,
    "BHA": 36,
    "CHE": 8,
    "CRY": 31,
    "EVE": 11,
    "FUL": 54,
    "HUL": 88,
    "IPS": 40,
    "LEE": 2,
    "LIV": 14,
    "MCI": 43,
    "MUN": 1,
    "NEW": 4,
    "NFO": 17,
    "SUN": 56,
    "TOT": 6,
}
LOGOS = {
    short: f"https://resources.premierleague.com/premierleague/badges/70/t{badge_id}.png"
    for short, badge_id in _BADGE_IDS.items()
}


# --------------------------------------------------------------------------
# Store readers
# --------------------------------------------------------------------------
def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def _effective_freshness() -> dict:
    """Combine freshness.json with authoritative timestamps from event stores.

    Each field uses the most direct, truthful timestamp available for that
    operation and never fabricates a synchronization time.
    """
    stored = _read_json(FRESHNESS_JSON, {})
    if not isinstance(stored, dict):
        stored = {}

    sync_state = _read_json(SYNC_STATE_JSON, {})
    pipeline = _read_json(PIPELINE_STATE_JSON, {})
    predictions = _read_json(PREDICTIONS_JSON, {})
    snapshots = _read_json(SNAPSHOTS_JSON, {})
    results = _read_json(RESULTS_JSON, {})
    matchweeks = _read_json(MATCHWEEKS_JSON, {})

    def _merge(section: str) -> dict:
        value = stored.get(section) or {}
        return dict(value) if isinstance(value, dict) else {}

    fixtures = _merge("fixtures")
    last_run = (sync_state.get("last_run") or {}) if isinstance(sync_state, dict) else {}
    sync_ok = last_run.get("status") == "ok" or last_run.get("ok") is True
    sync_at = last_run.get("finished_at") or last_run.get("started_at")
    if sync_ok and sync_at:
        fixtures["last_sync_at"] = sync_at

    preds = _merge("predictions")
    pred_at = predictions.get("generated_at") if isinstance(predictions, dict) else None
    if not pred_at and isinstance(pipeline, dict):
        for step in reversed(pipeline.get("steps") or []):
            if step.get("step") == "predict" and step.get("status") == "ok" and step.get("at"):
                pred_at = step.get("at")
                break
        if not pred_at and pipeline.get("last_success") and pipeline.get("n_fixtures"):
            pred_at = pipeline.get("last_success")
    if pred_at:
        preds["last_run"] = pred_at
    snap_at = snapshots.get("updated_at") if isinstance(snapshots, dict) else None
    if not snap_at and isinstance(pipeline, dict):
        for step in reversed(pipeline.get("steps") or []):
            if step.get("step") == "snapshots" and step.get("status") == "ok" and step.get("at"):
                snap_at = step.get("at")
                break
    if snap_at:
        preds["snapshots_updated_at"] = snap_at
    if isinstance(snapshots, dict) and isinstance(snapshots.get("snapshots"), dict):
        preds["snapshots"] = len(snapshots["snapshots"])

    results_block = _merge("results")
    res_at = results.get("updated_at") if isinstance(results, dict) else None
    if res_at:
        results_block["last_sync_at"] = res_at
    if isinstance(results, dict) and isinstance(results.get("results"), dict):
        results_block["completed"] = len(results["results"])

    evaluation = _merge("evaluation")
    eval_at = None
    if isinstance(matchweeks, dict):
        eval_at = matchweeks.get("at") or matchweeks.get("updated_at")
    if eval_at:
        evaluation["last_run"] = eval_at

    fresh = dict(stored)
    fresh["fixtures"] = fixtures
    fresh["predictions"] = preds
    fresh["results"] = results_block
    fresh["evaluation"] = evaluation
    return fresh


def _completed() -> list[dict]:
    """All completed matches, freshest sources winning, sorted by kickoff."""
    rows: dict[tuple[str, str, str], dict] = {}
    if MATCHES_CSV.exists():
        try:
            frame = pd.read_csv(MATCHES_CSV, low_memory=False)
        except (OSError, pd.errors.EmptyDataError):
            frame = pd.DataFrame()
        for _, r in frame.iterrows():
            if pd.isna(r.get("home_goals")) or pd.isna(r.get("away_goals")):
                continue
            key = (str(r["date"]), str(r["home_team"]), str(r["away_team"]))
            rows[key] = {
                "date": str(r["date"]),
                "time": str(r.get("time") or "15:00"),
                "season_code": str(r.get("season_code") or ""),
                "season": str(r.get("season") or config.SEASONS.get(str(r.get("season_code")), "")),
                "home": str(r["home_team"]),
                "away": str(r["away_team"]),
                "home_goals": int(r["home_goals"]),
                "away_goals": int(r["away_goals"]),
                "outcome": str(r.get("result") or ""),
                "matchweek": None,
            }
    # Workflow C may have synced results the pipeline has not processed yet.
    store = _read_json(RESULTS_JSON, {})
    for record in (store.get("results") or {}).values():
        key = (record["date"], record["home_team"], record["away_team"])
        rows[key] = {
            "date": record["date"],
            "time": str(record.get("time") or "15:00"),
            "season_code": str(record.get("season_code") or ""),
            "season": str(record.get("season") or ""),
            "home": record["home_team"],
            "away": record["away_team"],
            "home_goals": int(record["goals_home"]),
            "away_goals": int(record["goals_away"]),
            "outcome": str(record.get("actual_outcome") or ""),
            "matchweek": record.get("matchweek"),
        }

    # Enrich matchweek for matches that came from processed/matches.csv or
    # older stores without matchweek metadata. Results page filters by
    # matchweek, so leaving it None hides completed matches.
    mw_lookup: dict[tuple[str, str, str], object] = {}

    def _mw_put(sc: object, home: object, away: object, mw: object) -> None:
        if mw is None or pd.isna(mw):
            return
        sc_s, home_s, away_s = str(sc or "").strip(), str(home or "").strip(), str(away or "").strip()
        if sc_s and home_s and away_s:
            mw_lookup[(sc_s, home_s, away_s)] = mw

    if FIXTURES_CSV.exists():
        try:
            fx = pd.read_csv(FIXTURES_CSV, low_memory=False)
        except Exception:
            fx = pd.DataFrame()
        for _, rec in fx.iterrows():
            _mw_put(rec.get("season_code"), rec.get("home_team"), rec.get("away_team"), rec.get("matchweek"))

    snap_store = _read_json(SNAPSHOTS_JSON, {})
    for rec in (snap_store.get("snapshots") or {}).values():
        if not isinstance(rec, dict):
            continue
        _mw_put(rec.get("season_code"), rec.get("home_team"), rec.get("away_team"), rec.get("matchweek"))
        fid = str(rec.get("fixture_id") or "")
        if fid.count(":") >= 2:
            sc, home, away = fid.split(":", 2)
            _mw_put(sc, home, away, rec.get("matchweek"))

    eval_store = _read_json(EVALUATIONS_JSON, {})
    for rec in (eval_store.get("evaluations") or {}).values():
        if not isinstance(rec, dict):
            continue
        _mw_put(rec.get("season_code"), rec.get("home_team"), rec.get("away_team"), rec.get("matchweek"))

    for rec in (store.get("results") or {}).values():
        if isinstance(rec, dict):
            _mw_put(rec.get("season_code"), rec.get("home_team"), rec.get("away_team"), rec.get("matchweek"))

    for row in rows.values():
        if row.get("matchweek") is not None:
            continue
        key = (str(row.get("season_code") or "").strip(), str(row.get("home") or "").strip(), str(row.get("away") or "").strip())
        mw = mw_lookup.get(key)
        if mw is not None:
            row["matchweek"] = mw

    return sorted(rows.values(), key=lambda m: (m["date"], m["time"], m["home"]))


def _current_season(completed: list[dict]) -> list[dict]:
    return [m for m in completed if m["season_code"] == SEASON_CODE]


# --------------------------------------------------------------------------
# Prototype formulas
# --------------------------------------------------------------------------
def _largest_remainder(probabilities: tuple[float, float, float]) -> dict:
    """Round shares of 100 keeping the sum exactly 100."""
    scaled = [p * 100.0 for p in probabilities]
    base = [int(x // 1) for x in scaled]
    remainder = 100 - sum(base)
    order = sorted(range(3), key=lambda i: scaled[i] - base[i], reverse=True)
    for i in range(max(0, remainder)):
        base[order[i % 3]] += 1
    return {"home": base[0], "draw": base[1], "away": base[2]}


def _points_for(team: str, match: dict) -> int:
    if match["outcome"]:
        return {"H": 3, "D": 1, "A": 0}[match["outcome"]] \
            if match["home"] == team else \
            {"A": 3, "D": 1, "H": 0}[match["outcome"]]
    won = (match["home_goals"] > match["away_goals"]) == (match["home"] == team)
    drawn = match["home_goals"] == match["away_goals"]
    return 3 if won else 1 if drawn else 0


def _last5(matches: list[dict]) -> list[dict]:
    return matches[-5:]


def _team_matches(completed: list[dict], team: str,
                  venue: str | None = None) -> list[dict]:
    picked = [
        m for m in completed
        if (m["home"] == team or m["away"] == team)
        and (venue is None or (m["home"] == team if venue == "home" else m["away"] == team))
    ]
    return _last5(picked)


def _team_row(team: str, season_matches: list[dict], all_completed: list[dict]) -> dict:
    played = won = drawn = lost = gf = ga = 0
    for m in season_matches:
        mine, theirs = (m["home_goals"], m["away_goals"]) if m["home"] == team \
            else (m["away_goals"], m["home_goals"])
        gf += mine
        ga += theirs
        played += 1
        if mine > theirs:
            won += 1
        elif mine == theirs:
            drawn += 1
        else:
            lost += 1
    form = []
    for m in _team_matches(all_completed, team):
        mine, theirs = (m["home_goals"], m["away_goals"]) if m["home"] == team \
            else (m["away_goals"], m["home_goals"])
        form.append("W" if mine > theirs else "D" if mine == theirs else "L")
    form.reverse()  # the prototype lists the most recent result first
    short = config.SHORT_NAMES.get(team, "".join(ch for ch in team if ch.isalnum())[:3].upper())
    return {
        "team": team,
        "short": short,
        "played": played,
        "won": won,
        "drawn": drawn,
        "lost": lost,
        "gf": gf,
        "ga": ga,
        "gd": gf - ga,
        "points": won * 3 + drawn,
        "form": form,
    }


def _meetings(completed: list[dict], a: str, b: str, count: int = 5) -> list[dict]:
    """Meetings between two clubs, newest first (the prototype's order)."""
    pair = {a, b}
    found = [m for m in completed if {m["home"], m["away"]} == pair]
    return list(reversed(found[-count:]))


def _number(value: float) -> float | int:
    rounded = round(value, 1)
    return int(rounded) if rounded == int(rounded) else rounded


def _rates(completed: list[dict], home: str, away: str) -> dict:
    home5 = _team_matches(completed, home)
    away5 = _team_matches(completed, away)
    home_h = _team_matches(completed, home, "home")
    away_a = _team_matches(completed, away, "away")
    meetings = _meetings(completed, home, away)

    def ppg(matches: list[dict], side: str) -> float | None:
        if not matches:
            return None
        return sum(_points_for(side, m) for m in matches) / len(matches)

    def goals(matches: list[dict], team: str) -> tuple[float | None, float | None]:
        if not matches:
            return None, None
        gf = sum(m["home_goals"] if m["home"] == team else m["away_goals"] for m in matches)
        ga = sum(m["away_goals"] if m["home"] == team else m["home_goals"] for m in matches)
        return gf / len(matches), ga / len(matches)

    h_gf, h_ga = goals(home5, home)
    a_gf, a_ga = goals(away5, away)
    level = sum(1 for m in meetings if m["home_goals"] == m["away_goals"])
    return {
        "homeForm5Ppg": None if ppg(home5, home) is None else _number(ppg(home5, home)),
        "awayForm5Ppg": None if ppg(away5, away) is None else _number(ppg(away5, away)),
        "homeHomePpg": None if ppg(home_h, home) is None else _number(ppg(home_h, home)),
        "awayAwayPpg": None if ppg(away_a, away) is None else _number(ppg(away_a, away)),
        "homeGf5": None if h_gf is None else _number(h_gf),
        "homeGa5": None if h_ga is None else _number(h_ga),
        "awayGf5": None if a_gf is None else _number(a_gf),
        "awayGa5": None if a_ga is None else _number(a_ga),
        "h2hPpg": None if ppg(meetings, home) is None else _number(ppg(meetings, home)),
        "h2hLevelPct": None if not meetings else round(100.0 * level / len(meetings)),
        "xg": None,  # no reliable xG source for upcoming fixtures: honest dash
    }


# --------------------------------------------------------------------------
# DATA build
# --------------------------------------------------------------------------
def _predictions() -> list[dict]:
    payload = _read_json(PREDICTIONS_JSON, {})
    rows = [r for r in (payload.get("fixtures") or [])
            if r.get("home_team") and r.get("prob_home") is not None]
    return sorted(rows, key=lambda r: (str(r.get("date")), str(r.get("time"))))


def _fixture_store_rows() -> tuple[list[dict], bool]:
    """Read upcoming fixtures from the synchronized fixture store.

    Returns (rows, readable_store). readable_store is True when the fixture store
    exists and is readable (including a readable store that yields zero usable
    upcoming rows). Unknown kickoff time is preserved as empty/TBC-compatible
    value; never fabricate 15:00.
    """
    if not FIXTURES_CSV.exists():
        return [], False
    try:
        frame = pd.read_csv(FIXTURES_CSV, low_memory=False)
    except Exception:
        return [], False

    readable_store = True
    if frame.empty:
        return [], readable_store

    # Keep only upcoming/scheduled/rescheduled-style rows if status present.
    if "status" in frame.columns:
        status = frame["status"].astype(str).str.strip().str.lower()
        frame = frame[status.isin({"scheduled", "rescheduled"})].copy()
    if frame.empty:
        return [], readable_store

    rows: list[dict] = []
    for _, r in frame.iterrows():
        home = str(r.get("home_team") or "").strip()
        away = str(r.get("away_team") or "").strip()
        if not home or not away:
            continue
        date_val = r.get("date")
        date_str = ""
        if pd.notna(date_val):
            try:
                date_str = str(pd.Timestamp(date_val).date())
            except Exception:
                date_str = str(date_val).strip()
        raw_time = r.get("time")
        time_str = ""
        if pd.notna(raw_time):
            t = str(raw_time).strip()
            if t and t.lower() not in {"nan", "none", "nat", "tbc", "tbd"}:
                # Accept HH:MM[:SS] only; preserve unknown otherwise.
                parts = t.split(":")
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                    hh, mm = int(parts[0]), int(parts[1])
                    if 0 <= hh <= 23 and 0 <= mm <= 59:
                        time_str = f"{hh:02d}:{mm:02d}"
        fixture_id = str(r.get("fixture_id") or "").strip()
        match_id = str(r.get("match_id") or "").strip()
        if not match_id and date_str:
            match_id = f"{date_str}_{home}_{away}"
        rows.append({
            "fixture_id": fixture_id,
            "match_id": match_id,
            "date": date_str,
            "time": time_str,  # empty means unknown/TBC; never fabricate
            "home_team": home,
            "away_team": away,
            "season": str(r.get("season") or SEASON_LABEL),
            "matchweek": r.get("matchweek"),
            "status": str(r.get("status") or "scheduled"),
        })

    def _sort_key(row: dict):
        mw = row.get("matchweek")
        try:
            mw_val = float(mw)
        except Exception:
            mw_val = float("inf")
        return (mw_val, row.get("date") or "9999-99-99", row.get("time") or "99:99", row.get("home_team") or "")

    rows.sort(key=_sort_key)
    return rows, readable_store


def _sync_status() -> dict:
    state = _read_json(SYNC_STATE_JSON, {})
    last = state.get("last_run") if isinstance(state, dict) else None
    last = last if isinstance(last, dict) else {}
    status = str(last.get("status") or "").strip().lower()
    ok = bool(last.get("ok")) or status == "ok"
    partial = status == "partial"
    failed = (status in {"failed", "error"}) or (status and not ok and not partial)
    finished_at = last.get("finished_at") or last.get("started_at")
    return {
        "ok": ok,
        "partial": partial,
        "failed": failed,
        "status": status or ("ok" if ok else "unknown"),
        "finished_at": finished_at,
        "last_run": last,
    }


def _fixture_rows_authoritative() -> tuple[list[dict], bool, dict]:
    """Return authoritative upcoming matchweek rows from fixture store.

    Uses fixture_sync.upcoming() (real London time, no completed-cutoff). Fail-closed
    when sync failed/stale/invalid: returns empty fixtures with is_current False.
    """
    sync = _sync_status()
    store_readable = FIXTURES_CSV.exists()
    rows: list[dict] = []
    try:
        from src.data import fixture_sync
        # Do not pass completed matches as cutoff authority; upcoming() uses real London time.
        up = fixture_sync.upcoming(matches=None, store_path=FIXTURES_CSV)
        if up is not None and len(up):
            for _, r in up.iterrows():
                home = str(r.get("home_team") or "").strip()
                away = str(r.get("away_team") or "").strip()
                if not home or not away:
                    continue
                date_val = r.get("date")
                date_str = ""
                if pd.notna(date_val):
                    try:
                        date_str = str(pd.Timestamp(date_val).date())
                    except Exception:
                        date_str = str(date_val).strip()
                raw_time = r.get("time")
                time_str = ""
                if pd.notna(raw_time):
                    t = str(raw_time).strip()
                    if t and t.lower() not in {"nan", "none", "nat", "tbc", "tbd"}:
                        parts = t.split(":")
                        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                            hh, mm = int(parts[0]), int(parts[1])
                            if 0 <= hh <= 23 and 0 <= mm <= 59:
                                time_str = f"{hh:02d}:{mm:02d}"
                rows.append({
                    "fixture_id": str(r.get("fixture_id") or "").strip(),
                    "match_id": str(r.get("match_id") or "").strip() or (f"{date_str}_{home}_{away}" if date_str else ""),
                    "date": date_str,
                    "time": time_str,
                    "home_team": home,
                    "away_team": away,
                    "season": str(r.get("season") or SEASON_LABEL),
                    "matchweek": r.get("matchweek"),
                    "status": str(r.get("status") or "scheduled"),
                })
            store_readable = True
    except Exception:
        rows = []

    # Fail-closed: never present stale/invalid sync as current.
    last_run = sync.get("last_run") or {}
    sync_ok = bool(sync.get("ok")) and not bool(sync.get("failed"))
    sync_partial = bool(sync.get("partial"))
    has_rows = len(rows) > 0
    is_current = bool(sync_ok and not sync_partial and has_rows)
    reason = None
    if not has_rows:
        reason = "no_authoritative_upcoming_fixtures"
    if sync.get("failed"):
        reason = "sync_failed"
        is_current = False
    elif sync_partial:
        reason = "sync_partial"
        is_current = False
    if not sync_ok and not sync.get("failed"):
        reason = reason or "sync_not_ok"
        is_current = False
    # Fail-closed staleness: do not present old fixtures as current.
    try:
        finished_at = sync.get("finished_at")
        if finished_at:
            ts = pd.to_datetime(finished_at, utc=True, errors="coerce")
            if pd.notna(ts):
                age_hours = (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 3600.0
                max_age = float(os.environ.get("EPL_FIXTURE_MAX_AGE_HOURS", "30"))
                if age_hours > max_age:
                    reason = "sync_stale"
                    is_current = False
    except Exception:
        reason = reason or "sync_staleness_unknown"
        is_current = False
    if not store_readable:
        reason = "fixture_store_unreadable"
        is_current = False
        rows = []

    meta = {
        "is_current": is_current,
        "reason": reason,
        "sync_status": sync.get("status"),
        "sync_finished_at": sync.get("finished_at"),
    }
    return rows, is_current, meta


def build() -> dict:
    completed = _completed()
    current = _current_season(completed)
    predictions = _predictions()
    store_rows, fixtures_current, fixture_state = _fixture_rows_authoritative()

    pred_by_fixture_id: dict[str, dict] = {}
    pred_by_match_id: dict[str, dict] = {}
    for r in predictions:
        fid = str(r.get("fixture_id") or "").strip()
        mid = str(r.get("match_id") or "").strip()
        if fid:
            pred_by_fixture_id[fid] = r
        if mid:
            pred_by_match_id[mid] = r

    teams: set[str] = set()
    for m in current:
        teams.add(m["home"]); teams.add(m["away"])
    for r in store_rows:
        teams.add(r["home_team"]); teams.add(r["away_team"])
    for r in predictions:
        teams.add(str(r.get("home_team") or "")); teams.add(str(r.get("away_team") or ""))
    teams.discard("")
    table = [_team_row(team, [m for m in current if team in (m["home"], m["away"])], completed)
             for team in sorted(teams)]
    table.sort(key=lambda t: (-t["points"], -t["gd"], -t["gf"], t["team"]))
    for position, entry in enumerate(table, start=1):
        entry["position"] = position

    def _fixture_display_date(date_str: str) -> str:
        s = str(date_str or "").strip()
        if not s:
            return "Date TBC"
        try:
            d = date.fromisoformat(s[:10])
        except Exception:
            return "Date TBC"
        return f"{d.strftime('%a')} {d.day} {d.strftime('%b')} {d.year}"

    def _fixture_display_time(time_str: str) -> str:
        t = str(time_str or "").strip()
        if not t or t.lower() in {"nan", "none", "nat", "tbc", "tbd"}:
            return "TBC"
        parts = t.split(":")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            hh, mm = int(parts[0]), int(parts[1])
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                return f"{hh:02d}:{mm:02d}"
        return "TBC"

    fixtures = []
    for r in store_rows:
        fid = str(r.get("fixture_id") or "").strip()
        mid = str(r.get("match_id") or "").strip()
        pred = pred_by_fixture_id.get(fid) or pred_by_match_id.get(mid)
        date_iso = str(r.get("date") or "").strip()
        time_display = _fixture_display_time(r.get("time", ""))
        base = {
            "id": mid or fid or f"{date_iso}_{r.get('home_team','')}_{r.get('away_team','')}",
            "fixtureId": fid,
            "date": date_iso,
            "dateDisplay": _fixture_display_date(date_iso),
            "time": time_display,
            "dateTimeDisplay": f"{_fixture_display_date(date_iso)} · {time_display}" if _fixture_display_date(date_iso) != "Date TBC" else f"Date TBC · {time_display}",
            "home": r["home_team"],
            "away": r["away_team"],
            "season": r.get("season") or SEASON_LABEL,
            "matchweek": r.get("matchweek"),
        }
        meetings = [
            {"home": m.get("home"), "away": m.get("away"), "score": m.get("score"),
             "result": m.get("result"), "date": m.get("date"), "dateLabel": m.get("dateLabel"),
             "venue": m.get("venue"),
             "homeGoals": m.get("home_goals", m.get("homeGoals")),
             "awayGoals": m.get("away_goals", m.get("awayGoals")),
             "season": m.get("season") or SEASON_LABEL}
            for m in _meetings(completed, r["home_team"], r["away_team"])
        ]
        if pred is not None:
            pick_raw = str(pred.get("predicted") or "").upper()
            pick_map = {"H": "home", "D": "draw", "A": "away"}
            h = float(pred.get("prob_home", 0)) * 100
            d = float(pred.get("prob_draw", 0)) * 100
            a = float(pred.get("prob_away", 0)) * 100
            hr, dr, ar = round(h), round(d), round(a)
            gap = 100 - (hr + dr + ar)
            if gap != 0:
                # Largest remainder adjustment to preserve sum=100.
                fracs = {"home": h-hr, "draw": d-dr, "away": a-ar}
                key = max(fracs, key=lambda k: fracs[k]) if gap > 0 else min(fracs, key=lambda k: fracs[k])
                if key == "home": hr += gap
                elif key == "draw": dr += gap
                else: ar += gap
            base.update({
                "pick": pick_map.get(pick_raw, pred.get("predicted")),
                "chances": {"home": int(hr), "draw": int(dr), "away": int(ar)},
                "predictionPending": False,
                "modelVersion": pred.get("modelVersion") or pred.get("model_version"),
                "rates": _rates(completed, r["home_team"], r["away_team"]),
                "meetings": meetings,
            })
        else:
            base.update({"pick": None, "chances": None, "predictionPending": True, "modelVersion": None, "rates": _rates(completed, r["home_team"], r["away_team"]), "meetings": meetings})
        base["headToHead"] = meetings
        fixtures.append(base)

    evaluations = _read_json(EVALUATIONS_JSON, {})
    evaluation_map = evaluations.get("evaluations") or {}
    results_list = []
    for m in current:
        match_id = m.get("id") or m.get("match_id") or f"{m.get('date','')}_{m.get('home','')}_{m.get('away','')}"
        eval_key = f"{SEASON_CODE}:{m.get('home','')}:{m.get('away','')}"
        evaluation = evaluation_map.get(eval_key) or evaluation_map.get(str(match_id))
        actual = m.get("result") or m.get("outcome")
        predicted = (evaluation or {}).get("predicted_outcome")
        correct = (evaluation or {}).get("correct")
        home_goals = m.get("home_goals", m.get("homeGoals"))
        away_goals = m.get("away_goals", m.get("awayGoals"))
        score = m.get("score") or (f"{home_goals}-{away_goals}" if home_goals is not None and away_goals is not None else None)
        results_list.append({
            "date": m.get("date"),
            "dateLabel": m.get("dateLabel") or m.get("date"),
            "home": m.get("home"),
            "away": m.get("away"),
            "homeGoals": home_goals,
            "awayGoals": away_goals,
            "score": score,
            "actual": actual,
            "outcome": actual,
            "predicted": predicted,
            "pick": predicted,
            "correct": correct,
            "matchweek": (evaluation or {}).get("matchweek") if (evaluation or {}).get("matchweek") is not None else m.get("matchweek"),
        })

    # Authoritative matchweek from selected upcoming fixtures (not predictions).
    fixture_weeks = []
    for r in store_rows:
        try:
            if r.get("matchweek") is not None and not pd.isna(r.get("matchweek")):
                fixture_weeks.append(int(float(r.get("matchweek"))))
        except Exception:
            pass
    active = min(fixture_weeks) if fixture_weeks else None

    aggregates = _read_json(MATCHWEEKS_JSON, {})
    season_aggregates = aggregates.get("seasons", {}).get(SEASON_CODE, {})
    cutoff = max((m["date"] for m in current), default=None)
    progress = {}
    for key, week in (season_aggregates.get("matchweeks") or {}).items():
        try:
            number = int(key)
        except (TypeError, ValueError):
            continue
        counts = {
            "scheduled": int(week.get("scheduled") or 0),
            "completed": int(week.get("completed") or 0),
            "pending": int(week.get("pending") or 0),
        }
        progress[number] = counts
    finished = sorted(n for n, c in progress.items() if c["scheduled"] and c["completed"] >= c["scheduled"])
    later_outstanding = sorted(n for n, c in progress.items() if c["pending"] > 0 and (active is None or n > active))
    first_day = store_rows[0]["date"] if store_rows else (predictions[0].get("date") if predictions else cutoff)

    meta = {
        "season": SEASON_LABEL,
        "matchweek": active,
        "lastCompletedMatchweek": finished[-1] if finished else None,
        "nextMatchweek": later_outstanding[0] if later_outstanding else None,
        "dataCutoff": cutoff,
        "dateLong": (lambda d: f"{d.strftime('%A')}, {d.day} {d.strftime('%B')} {d.year}")(date.fromisoformat(first_day)) if first_day else "",
        "fixturesCurrent": bool(fixtures_current),
        "fixturesStatus": fixture_state.get("reason") or ("current" if fixtures_current else "not_current"),
        "syncStatus": fixture_state.get("sync_status"),
        "syncFinishedAt": fixture_state.get("sync_finished_at"),
    }

    if not fixtures_current:
        fixtures = []
        meta["matchweek"] = None
        meta["dateLong"] = ""
        meta["fixturesStatus"] = fixture_state.get("reason") or "not_current"

    freshness = _effective_freshness()
    try:
        freshness.setdefault("fixtures", {})
        freshness["fixtures"]["is_current"] = bool(fixtures_current)
        freshness["fixtures"]["status_reason"] = meta["fixturesStatus"]
    except Exception:
        pass

    matches_played = len(current)
    goals = sum(int(m.get("home_goals", 0) or 0) + int(m.get("away_goals", 0) or 0) for m in current)
    season_numbers = {
        "matchesPlayed": matches_played,
        "goals": goals,
        "goalsPerGame": round(goals / matches_played, 2) if matches_played else 0,
        "homeWins": sum(1 for m in current if int(m.get("home_goals",0) or 0) > int(m.get("away_goals",0) or 0)),
        "draws": sum(1 for m in current if int(m.get("home_goals",0) or 0) == int(m.get("away_goals",0) or 0)),
        "awayWins": sum(1 for m in current if int(m.get("home_goals",0) or 0) < int(m.get("away_goals",0) or 0)),
        "bothScored": sum(1 for m in current if int(m.get("home_goals",0) or 0) > 0 and int(m.get("away_goals",0) or 0) > 0),
        "cleanSheets": sum(1 for m in current if int(m.get("home_goals",0) or 0) == 0)
                     + sum(1 for m in current if int(m.get("away_goals",0) or 0) == 0),
    }

    return {
        "meta": meta,
        "seasonNumbers": season_numbers,
        "full": {"Man United": "Manchester United", "Man City": "Manchester City"},
        "club": CLUB,
        "logos": LOGOS,
        "table": table,
        "fixtures": fixtures,
        "performance": {
            "matchweeks": season_aggregates.get("matchweeks") or {},
            "season": season_aggregates.get("season") or {},
        },
        "results": results_list,
        "freshness": freshness,
    }


# --------------------------------------------------------------------------
# Live refresh (same object identity, so render.py's binding stays valid)
# --------------------------------------------------------------------------
_STORES = (RESULTS_JSON, PREDICTIONS_JSON, MATCHWEEKS_JSON, FRESHNESS_JSON,
           MATCHES_CSV, SYNC_STATE_JSON, FIXTURES_CSV, PIPELINE_STATE_JSON, SNAPSHOTS_JSON)
_last_fingerprint: tuple | None = None
_last_built_at: float = 0.0
TTL_SECONDS = 300.0

DATA: dict = {}


def _fingerprint() -> tuple:
    return tuple(
        (str(path), path.stat().st_mtime_ns) if path.exists() else (str(path), None)
        for path in _STORES
    )


def _fail_closed_data(reason: str = "refresh_failed") -> dict:
    return {
        "meta": {"season": SEASON_LABEL, "matchweek": None, "lastCompletedMatchweek": None,
                 "nextMatchweek": None, "dataCutoff": None, "dateLong": "",
                 "fixturesCurrent": False, "fixturesStatus": reason, "syncStatus": "failed"},
        "seasonNumbers": {"matchesPlayed": 0, "goals": 0, "goalsPerGame": 0, "homeWins": 0, "draws": 0, "awayWins": 0, "bothScored": 0, "cleanSheets": 0},
        "full": {"Man United": "Manchester United", "Man City": "Manchester City"},
        "club": CLUB, "logos": LOGOS, "table": [], "fixtures": [],
        "performance": {"matchweeks": {}, "season": {}}, "results": [],
        "freshness": _effective_freshness(),
    }


def refresh(ttl_seconds: float = TTL_SECONDS) -> dict:
    """Rebuild DATA in place when a store changed or the TTL elapsed.

    Fail-closed: on unexpected build failure, publish safe not-current DATA
    instead of stale fixtures-as-current.
    """
    global _last_fingerprint, _last_built_at
    now = time.monotonic()
    fingerprint = _fingerprint()
    if DATA and fingerprint == _last_fingerprint and now - _last_built_at < ttl_seconds:
        return DATA
    try:
        fresh = build()
    except Exception:
        fresh = _fail_closed_data("refresh_failed")
        DATA.clear(); DATA.update(fresh)
        _last_fingerprint = fingerprint; _last_built_at = now
        raise
    DATA.clear()
    DATA.update(fresh)
    _last_fingerprint = fingerprint
    _last_built_at = now
    return DATA


refresh(ttl_seconds=0.0)
