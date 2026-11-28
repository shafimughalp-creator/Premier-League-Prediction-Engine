"""Synchronise upcoming Premier League fixtures into a persistent store.

Phase 3 provider and fixture synchronization:
- Primary: football-data.org Free API v4 (``football-data-org``)
- Secondary: OpenFootball (``openfootball``)
- Free services only; no paid APIs/subscriptions and no credentials stored in code.
- ``sync-fixtures`` remains the sole owner of external fixture fetching.

Phase 4 handoff integration (additive): this module can emit a machine-
verifiable fixture-sync handoff artifact (``fixture_sync_handoff/v1``) bound to
the exact upstream run and fixture-store hash for downstream eligibility
verification. Handoff emission does not change provider precedence, store schema,
or legacy sync semantics.

Design rules
------------
* The store is ``data/fixtures/upcoming.csv`` (same path every existing consumer
  already reads), enriched with a stable ``fixture_id`` and an explicit
  ``status``. ``data/fixtures/sync_state.json`` records the run metadata.
* A fixture is keyed by ``"{season_code}:{home}:{away}"``. League fixtures are
  unique on that key, so a rescheduled kickoff keeps its identity while the
  date-derived ``match_id`` (the prediction-engine contract) is recomputed.
* The synchronisation is idempotent: re-running it with unchanged provider
  payloads leaves the store byte-identical and reports ``new=0, updated=0``.
* A fixture that disappears from a provider response is never deleted. Only an
  explicit provider cancellation, a provider postponement or a completed result
  in ``matches.csv`` changes its status or removes it.
* A failed or malformed provider response never overwrites the store. The run is
  reported as ``failed`` (all sources down) or ``partial`` (one source down).
* Source precedence is explicit: primary first, secondary as fallback. Conflicting
  provider data is never silently merged.
* No fabricated fixtures or predictions. Uncertain/conflicting fixture data fails
  closed (rejected/flagged) rather than being silently accepted.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.data import fixture_providers, sync_contract

log = logging.getLogger(__name__)

TIMEZONE = "Europe/London"
STATUS_SCHEDULED = "scheduled"
STATUS_RESCHEDULED = "rescheduled"
STATUS_POSTPONED = "postponed"
STATUS_CANCELLED = "cancelled"
STATUS_COMPLETED = "completed"
UPCOMING_STATUSES = (STATUS_SCHEDULED, STATUS_RESCHEDULED)

ODDS_COLUMNS = fixture_providers.ODDS_COLUMNS

KICKOFF_CERTAINTY_CONFIRMED = "confirmed"
KICKOFF_CERTAINTY_PROVISIONAL = "provisional"
KICKOFF_CERTAINTY_TBC = "tbc"
KICKOFF_CERTAINTY_UNKNOWN_LEGACY = "unknown_legacy"
KICKOFF_CERTAINTIES = (
    KICKOFF_CERTAINTY_CONFIRMED,
    KICKOFF_CERTAINTY_PROVISIONAL,
    KICKOFF_CERTAINTY_TBC,
    KICKOFF_CERTAINTY_UNKNOWN_LEGACY,
)

def _schedule_history_path() -> Path:
    return config.FIXTURES_DIR / "schedule_history.jsonl"

SCHEDULE_HISTORY_JSONL = _schedule_history_path()

STORE_COLUMNS = (
    "fixture_id", "season_code", "season", "matchweek", "round",
    "date", "time", "timezone", "home_team", "away_team", "status",
    "source", "match_id", *ODDS_COLUMNS, "first_seen_at", "updated_at",
    # Phase 5 additive kickoff-certainty/lifecycle fields (legacy-safe defaults).
    "kickoff_certainty", "kickoff_confirmed", "scheduled_kickoff_utc",
    "confirmed_kickoff_utc", "kickoff_basis",
)


class ProviderError(RuntimeError):
    """A provider response is missing or structurally unusable (compatibility)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _season_code(date: pd.Timestamp) -> str:
    if pd.isna(date):
        return config.CURRENT_SEASON
    start = date.year if date.month >= 7 else date.year - 1
    label = f"{start}/{str(start + 1)[-2:]}"
    for code, season_label in config.SEASONS.items():
        if season_label == label:
            return code
    return config.CURRENT_SEASON


def _fixture_id(season_code: str, home: str, away: str) -> str:
    return f"{season_code}:{home}:{away}"


def _store_path(path: str | Path | None = None) -> Path:
    return Path(path) if path is not None else config.FIXTURES_CSV


def _state_path(path: str | Path | None = None) -> Path:
    return Path(path) if path is not None else config.FIXTURE_SYNC_STATE


def _empty_store() -> pd.DataFrame:
    frame = pd.DataFrame(columns=list(STORE_COLUMNS))
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def _normalise_time(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "tbc", "tbd"}:
        return None
    parts = text.replace(".", ":").split(":")
    if len(parts) != 2:
        return None
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return f"{hour:02d}:{minute:02d}"


def _parse_date(value: object) -> pd.Timestamp:
    """Parse a provider date without swapping ISO month/day.

    openfootball publishes ISO ``YYYY-MM-DD`` dates while football-data uses
    ``DD/MM/YYYY``. Parsing both with ``dayfirst=True`` silently turns
    ``2026-10-11`` into 10 November (pandas warns about this). ISO is therefore
    tried first and day-first parsing is only the fallback.
    """
    if value is None:
        return pd.NaT
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(value).normalize()
    if isinstance(value, float) and np.isnan(value):
        return pd.NaT
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat"}:
        return pd.NaT
    try:
        parsed = pd.to_datetime(text, format="ISO8601", errors="coerce")
    except (TypeError, ValueError):
        parsed = pd.NaT
    if pd.isna(parsed):
        try:
            parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
        except (TypeError, ValueError):
            return pd.NaT
    if isinstance(parsed, pd.Series):
        parsed = parsed.iloc[0]
    if pd.isna(parsed):
        return pd.NaT
    return pd.Timestamp(parsed).normalize()


def _status_from_openfootball(match: dict) -> str:
    """Map the provider's optional flags to a canonical status (compatibility)."""
    raw = str(match.get("status") or "").strip().lower()
    if match.get("canceled") or match.get("cancelled") or raw in {
            "cancelled", "canceled", "abandoned"}:
        return STATUS_CANCELLED
    if raw in {"postponed", "pp", "pst"}:
        return STATUS_POSTPONED
    if match.get("score"):
        return STATUS_COMPLETED
    if not match.get("date"):
        return STATUS_POSTPONED
    return STATUS_SCHEDULED


# --------------------------------------------------------------------------
# Provider parsing (compatibility APIs)
# --------------------------------------------------------------------------
def parse_football_data(
    frame: pd.DataFrame, cutoff: pd.Timestamp
) -> tuple[list[dict], list[dict], int]:
    """Parse the football-data.co.uk fixture feed. Returns (rows, rejected, skipped)."""
    required = {"Div", "Date", "HomeTeam", "AwayTeam"}
    missing = required - set(frame.columns)
    if missing:
        raise ProviderError(f"football-data feed missing columns: {sorted(missing)}")
    from src.data import processing  # local import avoids a cycle

    rows: list[dict] = []
    rejected: list[dict] = []
    skipped = 0
    feed = frame[frame["Div"].astype(str).str.strip().str.upper() == "E0"]
    for _, source_row in feed.iterrows():
        date = _parse_date(source_row.get("Date"))
        home = processing.normalize_team(source_row.get("HomeTeam"))
        away = processing.normalize_team(source_row.get("AwayTeam"))
        if pd.isna(date):
            rejected.append({"source": "football-data", "home": home, "away": away,
                             "reason": "unparseable date"})
            continue
        if date <= cutoff:
            skipped += 1  # already completed (or stale feed); matches.csv is truth
            continue
        try:
            odds = processing._fixture_odds(source_row)
        except Exception as exc:  # prices are optional
            log.debug("odds extraction failed for %s vs %s: %s", home, away, exc)
            odds = {column: np.nan for column in ODDS_COLUMNS}
        parsed_time = _normalise_time(source_row.get("Time"))
        rows.append({
            "date": date,
            "time": parsed_time,
            "home_team": home,
            "away_team": away,
            "source": "football-data fixtures",
            "round": None,
            "status": STATUS_SCHEDULED,
            **{column: odds.get(column, np.nan) for column in ODDS_COLUMNS},
        })
    return rows, rejected, skipped


def parse_openfootball(
    payload: object, cutoff: pd.Timestamp
) -> tuple[list[dict], list[dict], int]:
    """Parse the openfootball published schedule. Returns (rows, rejected, skipped)."""
    if not isinstance(payload, dict) or not isinstance(payload.get("matches"), list):
        raise ProviderError("openfootball payload has no 'matches' list")
    from src.data import processing

    rows: list[dict] = []
    rejected: list[dict] = []
    skipped = 0
    for match in payload["matches"]:
        if not isinstance(match, dict):
            rejected.append({"source": "openfootball", "reason": "match is not an object"})
            continue
        status = _status_from_openfootball(match)
        if status == STATUS_COMPLETED:
            skipped += 1  # historical; matches.csv is the authority
            continue
        date = _parse_date(match.get("date"))
        home = processing.normalize_team(match.get("team1"))
        away = processing.normalize_team(match.get("team2"))
        if pd.notna(date) and date <= cutoff:
            skipped += 1
            continue
        parsed_time = _normalise_time(match.get("time"))
        rows.append({
            "date": date,
            "time": parsed_time,
            "home_team": home,
            "away_team": away,
            "source": "openfootball schedule",
            "round": match.get("round"),
            "status": status,
            **{column: np.nan for column in ODDS_COLUMNS},
        })
    return rows, rejected, skipped


def collect_sources(
    fetch: bool, cutoff: pd.Timestamp, raw_dir: str | Path | None = None,
    *, allow_secondary: bool = False,
) -> tuple[list[dict], list[dict], dict, int]:
    """Collect fixtures from the sole production provider (football-data.org v4).

    OpenFootball is retained as an explicit diagnostic-only adapter and is NOT
    used as an automatic production fallback. Secondary collection is disabled by
    default and may only be enabled explicitly for diagnostics.
    """
    raw = Path(raw_dir) if raw_dir is not None else config.RAW_DIR
    rejected: list[dict] = []
    sources: dict[str, dict] = {}
    skipped = 0

    primary = fixture_providers.fetch_football_data_org_v4(fetch=fetch, cutoff=cutoff, raw_dir=raw)
    skipped += int(primary.skipped or 0)
    sources[primary.provider] = primary.status_block()

    incoming = list(primary.rows)
    rejected.extend(list(primary.rejected))
    precedence_summary = {
        "strategy": "primary_only_no_automatic_fallback",
        "primary_provider": primary.provider,
        "primary_status": primary.status,
        "primary_rows": len(primary.rows),
        "selected_rows": len(incoming),
        "conflicts": [],
    }

    if allow_secondary:
        secondary = fixture_providers.fetch_openfootball(fetch=fetch, cutoff=cutoff, raw_dir=raw)
        skipped += int(secondary.skipped or 0)
        sources[secondary.provider] = secondary.status_block()
        incoming, precedence_rejected, precedence_summary = fixture_providers.apply_source_precedence(primary, secondary)
        rejected.extend(precedence_rejected)
        precedence_summary["strategy"] = "primary_then_secondary_diagnostic_only_no_silent_merge"

    sources["_strategy"] = precedence_summary
    return incoming, rejected, sources, skipped


# --------------------------------------------------------------------------
# Store handling
# --------------------------------------------------------------------------
def _apply_legacy_kickoff_defaults(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in STORE_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    # Legacy rows without explicit certainty fields must never be promoted to confirmed.
    for col in ["kickoff_certainty", "kickoff_basis", "scheduled_kickoff_utc", "confirmed_kickoff_utc"]:
        if col in frame.columns:
            frame[col] = frame[col].astype("object")
    if "kickoff_confirmed" in frame.columns:
        frame["kickoff_confirmed"] = frame["kickoff_confirmed"].astype("object")
    if "kickoff_certainty" in frame.columns:
        cert = frame["kickoff_certainty"].astype("object")
        missing = cert.isna() | cert.astype(str).str.strip().str.lower().isin({"", "nan", "none"})
        frame.loc[missing, "kickoff_certainty"] = KICKOFF_CERTAINTY_UNKNOWN_LEGACY
        frame.loc[missing, "kickoff_confirmed"] = False
        frame.loc[missing, "confirmed_kickoff_utc"] = np.nan
        kc = frame["kickoff_basis"].astype("object")
        frame.loc[missing & (kc.isna() | kc.astype(str).str.strip().str.lower().isin({"", "nan", "none"})), "kickoff_basis"] = "unknown_legacy"
    # Normalize match_id: unknown date => None/NaN
    if "match_id" in frame.columns:
        frame.loc[frame["date"].isna(), "match_id"] = np.nan
    return frame[list(STORE_COLUMNS)]


def _parse_store_frame(frame: pd.DataFrame) -> pd.DataFrame | None:
    if "fixture_id" not in frame.columns or "status" not in frame.columns:
        return None  # legacy schema; the next sync migrates it
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = _apply_legacy_kickoff_defaults(frame)

    # Phase 5: enforce schedule-bound confirmation evidence on load (fail closed).
    if "kickoff_certainty" in frame.columns:
        for idx, row in frame.iterrows():
            certainty = str(row.get("kickoff_certainty") or "").strip().lower()
            if certainty != KICKOFF_CERTAINTY_CONFIRMED:
                continue
            scheduled_kickoff_utc = row.get("scheduled_kickoff_utc")
            confirmed_kickoff_utc = row.get("confirmed_kickoff_utc")
            if pd.isna(scheduled_kickoff_utc):
                scheduled_kickoff_utc = None
            if pd.isna(confirmed_kickoff_utc):
                confirmed_kickoff_utc = None
            if scheduled_kickoff_utc is None:
                try:
                    from src.prediction import snapshots as _snap
                    scheduled_kickoff_utc = _snap.kickoff_instant(row.get("date"), row.get("time"))
                except Exception:
                    scheduled_kickoff_utc = None
            row_dict = row.to_dict()
            row_dict["confirmed_kickoff_utc"] = confirmed_kickoff_utc
            if not _confirmed_evidence_bound_to_schedule(row_dict, scheduled_utc=scheduled_kickoff_utc):
                frame.at[idx, "kickoff_certainty"] = KICKOFF_CERTAINTY_PROVISIONAL
                frame.at[idx, "kickoff_confirmed"] = False
                frame.at[idx, "confirmed_kickoff_utc"] = np.nan
                basis = str(row.get("kickoff_basis") or "").strip().lower()
                if basis in {"confirmed_schedule_basis_at_creation", "confirmed_provider", "confirmed_evidence"}:
                    frame.at[idx, "kickoff_basis"] = "provider_scheduled"
                if scheduled_kickoff_utc is not None and ("scheduled_kickoff_utc" in frame.columns):
                    frame.at[idx, "scheduled_kickoff_utc"] = scheduled_kickoff_utc
    return frame


def load_store(path: str | Path | None = None, *, data: bytes | None = None) -> pd.DataFrame | None:
    """Return the persisted store, or ``None`` for a missing/legacy/unreadable file.

    When ``data`` is provided, the store is parsed from those exact bytes instead
    of reading ``path`` from disk (used for TOCTOU-safe verified consumption).
    """
    import io

    if data is not None:
        if len(data) == 0:
            return None
        try:
            frame = pd.read_csv(io.BytesIO(bytes(data)), dtype={"season_code": str})
        except Exception as exc:
            log.warning("Fixture store bytes unreadable: %s", exc)
            return None
        return _parse_store_frame(frame)

    store = _store_path(path)
    if not store.exists() or store.stat().st_size == 0:
        return None
    try:
        frame = pd.read_csv(store, dtype={"season_code": str})
    except Exception as exc:
        log.warning("Fixture store unreadable: %s", exc)
        return None
    return _parse_store_frame(frame)


def _records(frame: pd.DataFrame | None, now: str) -> list[dict]:
    """Canonical dict records from a store frame (migrates the legacy schema)."""
    if frame is None or len(frame) == 0:
        return []
    records = []
    for _, row in frame.iterrows():
        date = _parse_date(row.get("date"))
        raw_code = row.get("season_code")
        season_code = ("" if pd.isna(raw_code) else str(raw_code)) or _season_code(date)
        home = str(row.get("home_team") or "").strip()
        away = str(row.get("away_team") or "").strip()
        record = {column: row.get(column) for column in STORE_COLUMNS}
        time_val = _normalise_time(row.get("time"))
        # Legacy schema migration: rows lacking kickoff certainty fields get a
        # safe unknown_legacy interpretation. We do NOT fabricate confirmation.
        has_certainty = "kickoff_certainty" in row.index and pd.notna(row.get("kickoff_certainty")) and str(row.get("kickoff_certainty")).strip() != ""
        certainty = str(row.get("kickoff_certainty")).strip().lower() if has_certainty else KICKOFF_CERTAINTY_UNKNOWN_LEGACY
        if certainty not in KICKOFF_CERTAINTIES:
            certainty = KICKOFF_CERTAINTY_UNKNOWN_LEGACY
        # Phase 5: persisted confirmed status without valid schedule-bound evidence must fail closed.
        downgraded_confirmed = False
        scheduled_kickoff_utc = row.get("scheduled_kickoff_utc")
        confirmed_kickoff_utc = row.get("confirmed_kickoff_utc")
        kickoff_basis = row.get("kickoff_basis")
        if pd.isna(scheduled_kickoff_utc): scheduled_kickoff_utc = None
        if pd.isna(confirmed_kickoff_utc): confirmed_kickoff_utc = None
        if pd.isna(kickoff_basis): kickoff_basis = None
        if scheduled_kickoff_utc is None:
            try:
                from src.prediction import snapshots as _snap
                scheduled_kickoff_utc = _snap.kickoff_instant(date, time_val)
            except Exception:
                scheduled_kickoff_utc = None
        row_dict = dict(row)
        row_dict["confirmed_kickoff_utc"] = confirmed_kickoff_utc
        if certainty == KICKOFF_CERTAINTY_CONFIRMED and not _confirmed_evidence_bound_to_schedule(row_dict, scheduled_utc=scheduled_kickoff_utc):
            certainty = KICKOFF_CERTAINTY_PROVISIONAL
            downgraded_confirmed = True
        kickoff_confirmed = row.get("kickoff_confirmed")
        if not has_certainty:
            kickoff_confirmed = False
        elif isinstance(kickoff_confirmed, str):
            kickoff_confirmed = kickoff_confirmed.strip().lower() in {"1", "true", "yes"}
        else:
            kickoff_confirmed = bool(kickoff_confirmed) if pd.notna(kickoff_confirmed) else (certainty == KICKOFF_CERTAINTY_CONFIRMED)
        if downgraded_confirmed:
            kickoff_confirmed = False
            confirmed_kickoff_utc = None
            if str(kickoff_basis or "").strip().lower() in {"confirmed_schedule_basis_at_creation", "confirmed_provider", "confirmed_evidence"}:
                kickoff_basis = "provider_scheduled"
        record.update({
            "date": date,
            "season_code": season_code,
            "season": config.SEASONS.get(season_code, ""),
            "home_team": home,
            "away_team": away,
            "fixture_id": str(row.get("fixture_id") or _fixture_id(season_code, home, away)),
            "status": str(row.get("status") or STATUS_SCHEDULED).lower(),
            "time": time_val,
            "timezone": TIMEZONE,
            "match_id": _match_id(date, home, away) if pd.notna(date) else None,
            "first_seen_at": row.get("first_seen_at") or now,
            "updated_at": row.get("updated_at") or now,
            "kickoff_certainty": certainty,
            "kickoff_confirmed": kickoff_confirmed,
            "scheduled_kickoff_utc": scheduled_kickoff_utc,
            "confirmed_kickoff_utc": confirmed_kickoff_utc,
            "kickoff_basis": kickoff_basis,
        })
        records.append(record)
    return records


def _match_id(date: pd.Timestamp, home: str, away: str) -> str | None:
    if pd.isna(date):
        return None
    stamp = pd.Timestamp(date).strftime("%Y-%m-%d")
    return f"{stamp}_{home}_{away}"


def _has_confirmed_kickoff_evidence(row: dict | None) -> bool:
    """Phase 5 confirmation-evidence contract.

    A kickoff may be treated as confirmed only when authoritative, independent
    confirmation evidence is present and bound to the fixture/schedule.

    NOT sufficient by itself: scheduled kickoff timestamp, non-empty time field,
    boolean confirmed flag, legacy/default 15:00, unknown legacy metadata, or a
    ``confirmed_kickoff_utc`` copied from the scheduled kickoff without
    independent structured evidence.

    Current architecture limitation: free provider feeds do not provide
    verifiable independent confirmation evidence. Therefore this function fails
    closed unless a structured ``kickoff_confirmation_evidence`` (or
    ``confirmed_kickoff_evidence``) object contains a recognized type, non-empty
    reference not equal to scheduled kickoff text, and a parseable
    ``confirmed_kickoff_utc``. This is a contract-level attestation record, not
    cryptographic/external verification.
    """
    if not row or not isinstance(row, dict):
        return False
    evidence = row.get("kickoff_confirmation_evidence")
    if not isinstance(evidence, dict):
        evidence = row.get("confirmed_kickoff_evidence")
    if not isinstance(evidence, dict):
        return False
    ev_type = str(evidence.get("type") or "").strip().lower()
    ev_ref = str(evidence.get("reference") or "").strip()
    allowed_types = {"authoritative_provider_confirmed", "operator_attested_confirmed"}
    if ev_type not in allowed_types or not ev_ref:
        return False
    # Reference must not be a mere copy of scheduled/confirmed timestamp text.
    for forbidden in (row.get("scheduled_kickoff_utc"), row.get("confirmed_kickoff_utc")):
        if forbidden is not None and not (isinstance(forbidden, float) and pd.isna(forbidden)):
            if ev_ref == str(forbidden).strip():
                return False
    confirmed_utc = row.get("confirmed_kickoff_utc")
    if confirmed_utc is None or (isinstance(confirmed_utc, float) and pd.isna(confirmed_utc)):
        return False
    text = str(confirmed_utc).strip()
    if not text or text.lower() in {"nan", "none", "nat", ""}:
        return False
    try:
        ts = pd.to_datetime(text, utc=True, errors="coerce")
    except Exception:
        return False
    return pd.notna(ts)


def _parse_confirmed_kickoff_utc(value) -> pd.Timestamp | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat", ""}:
        return None
    try:
        ts = pd.to_datetime(text, utc=True, errors="coerce")
    except Exception:
        return None
    return None if pd.isna(ts) else ts


def _confirmed_evidence_bound_to_schedule(row: dict | None, *, scheduled_utc: str | None) -> bool:
    """Phase 5: confirmation evidence must be parseable and bound to current schedule.

    A confirmed kickoff is valid only when authoritative confirmation evidence is
    present and bound to the fixture's current scheduled kickoff. Scheduled time
    alone, boolean flag alone, legacy/default 15:00, unknown legacy metadata, or
    evidence bound to a different schedule are insufficient.
    """
    if not row or not isinstance(row, dict) or not scheduled_utc:
        return False
    confirmed_ts = _parse_confirmed_kickoff_utc(row.get("confirmed_kickoff_utc"))
    if confirmed_ts is None:
        return False
    try:
        sched_ts = pd.to_datetime(scheduled_utc, utc=True, errors="coerce")
    except Exception:
        return None is not None
    if pd.isna(sched_ts):
        return False
    # Bind evidence to current schedule. Exact instant match is required.
    if confirmed_ts != sched_ts:
        return False
    return _has_confirmed_kickoff_evidence(row)


def _derive_kickoff_certainty(
    *,
    date,
    time,
    existing: dict | None = None,
    row: dict | None = None,
    source: str | None = None,
    scheduled_utc: str | None = None,
) -> tuple[str, bool, str | None, str | None]:
    """Derive a safe kickoff-certainty classification.

    Fail-closed: no provider scheduled time is treated as confirmed kickoff, and
    missing/legacy placeholders are never promoted to confirmed. Legacy rows with
    no certainty fields are marked unknown_legacy by _records migration.
    Confirmed requires explicit confirmation evidence bound to current schedule.
    """
    existing = existing or {}
    row = row or {}
    ex_cert = str(existing.get("kickoff_certainty") or "").strip().lower()

    # Candidate confirmation evidence: prefer explicit row evidence, then existing.
    candidate_evidence = row if _confirmed_evidence_bound_to_schedule(row, scheduled_utc=scheduled_utc) else None
    if candidate_evidence is None and _confirmed_evidence_bound_to_schedule(existing, scheduled_utc=scheduled_utc):
        candidate_evidence = existing

    # Preserve/accept explicit confirmation only when backed by valid bound evidence.
    if ex_cert == KICKOFF_CERTAINTY_CONFIRMED and candidate_evidence is not None:
        confirmed_utc = _parse_confirmed_kickoff_utc(candidate_evidence.get("confirmed_kickoff_utc"))
        confirmed_utc_str = confirmed_utc.isoformat().replace("+00:00", "Z") if confirmed_utc is not None else scheduled_utc
        return KICKOFF_CERTAINTY_CONFIRMED, True, str(candidate_evidence.get("kickoff_basis") or existing.get("kickoff_basis") or "confirmed_evidence"), confirmed_utc_str
    # Any claimed confirmed certainty without bound evidence fails closed.
    if ex_cert == KICKOFF_CERTAINTY_CONFIRMED:
        ex_cert = KICKOFF_CERTAINTY_PROVISIONAL

    if pd.isna(date):
        return KICKOFF_CERTAINTY_TBC, False, "date_unknown", None

    raw_time = "" if time is None else str(time).strip()
    if raw_time.lower() in {"nan", "none", "", "nat", "tbc", "tbd"}:
        return KICKOFF_CERTAINTY_TBC, False, "time_unknown", None
    # Strict time validation: malformed/non-empty time fails closed.
    parts = raw_time.replace(".", ":").split(":")
    valid_time = False
    if len(parts) == 2:
        try:
            hour, minute = int(parts[0]), int(parts[1])
            valid_time = 0 <= hour <= 23 and 0 <= minute <= 59
        except Exception:
            valid_time = False
    if not valid_time:
        return KICKOFF_CERTAINTY_TBC, False, "time_invalid", None

    # Known date+time from current providers is at most provisional unless
    # explicitly confirmed by authoritative evidence (not available in current
    # free feeds). Never silently promote to confirmed.
    basis = "provider_scheduled"
    if ex_cert == KICKOFF_CERTAINTY_PROVISIONAL:
        basis = str(existing.get("kickoff_basis") or basis)
    return KICKOFF_CERTAINTY_PROVISIONAL, False, basis, None


def _kickoff_fields(row: dict, existing: dict | None = None) -> dict:
    scheduled_utc = None
    try:
        from src.prediction import snapshots as _snap
        scheduled_utc = _snap.kickoff_instant(row.get("date"), row.get("time"))
    except Exception:
        scheduled_utc = None

    certainty, confirmed, basis, confirmed_utc = _derive_kickoff_certainty(
        date=row.get("date"),
        time=row.get("time"),
        existing=existing,
        row=row,
        source=row.get("source"),
        scheduled_utc=scheduled_utc,
    )
    if certainty != KICKOFF_CERTAINTY_CONFIRMED:
        confirmed_utc = None
    return {
        "kickoff_certainty": certainty,
        "kickoff_confirmed": bool(confirmed),
        "scheduled_kickoff_utc": scheduled_utc,
        "confirmed_kickoff_utc": confirmed_utc,
        "kickoff_basis": basis,
    }


def append_schedule_history(events: list[dict], path: str | Path | None = None) -> None:
    if not events:
        return
    target = Path(path) if path is not None else _schedule_history_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as f:
        for ev in events:
            f.write(json.dumps(ev, sort_keys=True, ensure_ascii=False) + "\n")


def _completed_ids(matches: pd.DataFrame) -> set[str]:
    if matches is None or len(matches) == 0:
        return set()
    frame = matches.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    codes = (frame["season_code"].astype(str) if "season_code" in frame.columns
             else frame["date"].map(_season_code))
    return {_fixture_id(code, home, away)
            for code, home, away in zip(codes, frame["home_team"], frame["away_team"])}


def _validate_row(row: dict, known_teams: set[str]) -> str | None:
    home, away = row["home_team"], row["away_team"]
    if not home or not away or home.lower() == "nan" or away.lower() == "nan":
        return "missing team"
    if home == away:
        return "identical home and away team"
    unknown = {home, away} - known_teams
    if known_teams and unknown:
        return f"unknown team mapping: {sorted(unknown)}"
    # Phase 5: unknown/TBC date is representable (nullable match_id, TBC certainty).
    # We do not reject it outright; downstream eligibility will block prediction.
    if row["status"] in (STATUS_SCHEDULED, STATUS_RESCHEDULED) and pd.isna(row["date"]):
        return None
    return None


def _same(a: object, b: object) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if isinstance(a, pd.Timestamp) or isinstance(b, pd.Timestamp):
        if pd.isna(a) or pd.isna(b):
            return False
        return pd.Timestamp(a).normalize() == pd.Timestamp(b).normalize()
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _merge_odds(old: dict, new: dict) -> dict:
    merged = {}
    for column in ODDS_COLUMNS:
        value = new.get(column)
        merged[column] = old.get(column) if pd.isna(value) else value
    return merged


def _merge(
    existing: list[dict], incoming: list[dict], matches: pd.DataFrame, now: str
) -> tuple[pd.DataFrame, dict, list[dict], list[dict]]:
    if matches is not None and len(matches) > 0 and "home_team" in matches.columns:
        known = set(matches["home_team"]) | set(matches["away_team"])
    else:
        known = set()
    completed = _completed_ids(matches)
    counts = {"new": 0, "updated": 0, "unchanged": 0, "postponed": 0,
              "cancelled": 0, "completed": 0, "retained": 0, "duplicates": 0,
              "rejected": 0}
    rejected: list[dict] = []

    # Fill schedule metadata (round/matchweek) across available provider rows
    # without silently merging conflicting fixture records.
    schedule = {}
    for row in incoming:
        if row.get("round"):
            schedule[_fixture_id(_season_code(row["date"]), row["home_team"],
                                 row["away_team"])] = row["round"]

    existing_by_id = {record["fixture_id"]: record for record in existing}
    seen: set[str] = set()
    merged: list[dict] = []
    accepted_by_id: dict[str, dict] = {}
    # Primary-selected rows are expected first from collect_sources; preserve
    # deterministic ordering for stability.
    ordered = list(incoming)

    history_events: list[dict] = []

    for row in ordered:
        row = dict(row)
        date = row.get("date", pd.NaT)
        if pd.notna(date):
            date = pd.Timestamp(date).normalize()
        season_code = _season_code(date)
        fixture_id = _fixture_id(season_code, row["home_team"], row["away_team"])

        # Phase 5: unknown incoming date must not silently create a wrong identity.
        # Attempt safe unambiguous match to existing same-team record.
        if pd.isna(date):
            same_team_existing = [
                rec for rec in existing_by_id.values()
                if rec.get("home_team") == row.get("home_team") and rec.get("away_team") == row.get("away_team")
            ]
            if len(same_team_existing) == 1:
                old_rec = same_team_existing[0]
                season_code = str(old_rec.get("season_code") or season_code)
                fixture_id = str(old_rec.get("fixture_id") or fixture_id)
            elif len(same_team_existing) > 1:
                rejected.append({
                    "source": row.get("source"),
                    "home": row.get("home_team"),
                    "away": row.get("away_team"),
                    "reason": "ambiguous_unknown_date_identity",
                })
                counts["rejected"] += 1
                continue
        row.update({"date": date, "season_code": season_code,
                    "season": config.SEASONS.get(season_code, ""),
                    "fixture_id": fixture_id,
                    "timezone": TIMEZONE,
                    "match_id": _match_id(date, row["home_team"], row["away_team"])})
        row["round"] = row.get("round") or schedule.get(fixture_id)
        if row["round"]:
            matchweek = pd.to_numeric(
                pd.Series([row["round"]]).astype(str).str.extract(r"(\d+)")[0],
                errors="coerce").iloc[0]
            row["matchweek"] = matchweek

        reason = _validate_row(row, known)
        if reason:
            rejected.append({"source": row.get("source"), "home": row["home_team"],
                             "away": row["away_team"], "reason": reason})
            continue
        if fixture_id in completed:
            # A provider entry that matches a result already in matches.csv is
            # stale (providers can lag); history is authoritative.
            counts["completed"] += 1
            continue
        if fixture_id in seen:
            prev = accepted_by_id.get(fixture_id, {})
            material_keys = ("date", "time", "status", "home_team", "away_team", "season_code", "round")
            conflict_fields = [k for k in material_keys if not _same(prev.get(k), row.get(k))]
            if conflict_fields:
                counts["rejected"] += 1
                rejected.append({
                    "source": row.get("source"),
                    "home": row.get("home_team"),
                    "away": row.get("away_team"),
                    "fixture_id": fixture_id,
                    "reason": "conflicting_duplicate_provider_observation",
                    "conflict_fields": conflict_fields,
                })
            else:
                counts["duplicates"] += 1
            continue
        seen.add(fixture_id)

        old = existing_by_id.get(fixture_id)
        row.update(_kickoff_fields(row, existing=old))
        if old is None:
            if row["status"] == STATUS_CANCELLED:
                counts["cancelled"] += 1
            elif row["status"] == STATUS_POSTPONED:
                counts["postponed"] += 1
            else:
                counts["new"] += 1
            row.update({"first_seen_at": now, "updated_at": now})
            accepted = {column: row.get(column) for column in STORE_COLUMNS}
            merged.append(accepted)
            accepted_by_id[fixture_id] = accepted
            history_events.append({
                "observed_at": now, "fixture_id": fixture_id, "event": "observed_new",
                "lifecycle_status": row.get("status"), "kickoff_certainty": row.get("kickoff_certainty"),
                "date": None if pd.isna(row.get("date")) else pd.Timestamp(row.get("date")).strftime("%Y-%m-%d"),
                "time": row.get("time"), "source": row.get("source"),
            })
            continue

        candidate = dict(old)
        candidate.update({
            "season_code": season_code,
            "season": row["season"],
            "round": row.get("round") or old.get("round"),
            "matchweek": row.get("matchweek") if pd.notna(row.get("matchweek")) else old.get("matchweek"),
            "source": row.get("source") if not pd.isna(row.get("mkt_home")) else old.get("source"),
            **_merge_odds(old, row),
        })
        date_changed = not _same(old.get("date"), row["date"]) or not _same(
            old.get("time"), row.get("time"))

        if row["status"] == STATUS_CANCELLED:
            candidate["status"] = STATUS_CANCELLED
            candidate["date"] = old.get("date") if pd.isna(row["date"]) else row["date"]
            counts["cancelled"] += 1
        elif row["status"] == STATUS_POSTPONED:
            candidate["status"] = STATUS_POSTPONED
            candidate["date"] = old.get("date") if pd.isna(row["date"]) else row["date"]
            counts["postponed"] += 1
        else:
            if date_changed:
                candidate["status"] = STATUS_RESCHEDULED
            elif old.get("status") in (STATUS_POSTPONED, STATUS_CANCELLED):
                candidate["status"] = STATUS_SCHEDULED  # reinstated by the provider
            else:
                candidate["status"] = old.get("status") or STATUS_SCHEDULED
            candidate["date"] = row["date"]
            new_time = row.get("time")
            if new_time is None or (isinstance(new_time, float) and pd.isna(new_time)) or str(new_time).strip().lower() in {"", "nan", "none", "nat"}:
                # Missing provider time must not overwrite an existing known time with emptiness
                # unless the date also became unknown/TBC; preserve old time for stability.
                new_time = old.get("time")
            candidate["time"] = new_time
            candidate["match_id"] = _match_id(candidate["date"], candidate["home_team"],
                                              candidate["away_team"])

        candidate.update(_kickoff_fields(candidate, existing=old))
        changed_cols = [column for column in STORE_COLUMNS
                        if column not in ("first_seen_at", "updated_at") and not _same(candidate.get(column), old.get(column))]
        if changed_cols:
            candidate["updated_at"] = now
            counts["updated"] += 1
            history_events.append({
                "observed_at": now, "fixture_id": fixture_id, "event": "updated",
                "changed_fields": changed_cols,
                "from": {c: (None if pd.isna(old.get(c)) else str(old.get(c))) for c in changed_cols},
                "to": {c: (None if pd.isna(candidate.get(c)) else str(candidate.get(c))) for c in changed_cols},
                "lifecycle_status": candidate.get("status"), "kickoff_certainty": candidate.get("kickoff_certainty"),
                "source": row.get("source"),
            })
        else:
            counts["unchanged"] += 1
        merged.append(candidate)
        accepted_by_id[fixture_id] = candidate

    # Fixtures absent from the response are retained unless a result exists.
    for fixture_id, old in existing_by_id.items():
        if fixture_id in seen:
            continue
        if fixture_id in completed or old.get("status") == STATUS_COMPLETED:
            counts["completed"] += 1
            continue
        counts["retained"] += 1
        merged.append(old)
        accepted_by_id.setdefault(fixture_id, old)

    counts["rejected"] = len(rejected)
    frame = pd.DataFrame(merged, columns=list(STORE_COLUMNS))
    if len(frame):
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame = frame.sort_values(["date", "time", "home_team"],
                                  kind="mergesort", na_position="last")
    frame = frame.reset_index(drop=True)
    return frame, counts, rejected, history_events


# --------------------------------------------------------------------------
# Synchronisation
# --------------------------------------------------------------------------
def _validate_primary_completeness(primary_block: dict, incoming_rows: list[dict]) -> tuple[bool, str | None]:
    """Fail-closed completeness validation for sole production provider."""
    if not isinstance(primary_block, dict):
        return False, "missing_primary_status"
    status = str(primary_block.get("status") or "").lower()
    if status in {"failed", "missing", "rate_limited", "skipped"}:
        return False, f"primary_{status}"
    comp = primary_block.get("completeness") if isinstance(primary_block.get("completeness"), dict) else {}
    rs_ok = comp.get("resultSet_ok")
    if rs_ok is False:
        return False, str(comp.get("resultSet_reason") or "incomplete_result_set")
    payload_count = comp.get("payload_match_count")
    if isinstance(payload_count, int) and payload_count <= 0:
        return False, "empty_payload"
    # All rows rejected at row level is not a transport/completeness failure;
    # sync should continue with 0 usable rows and record rejections.
    rejected_rows = int(comp.get("rejected_rows") or 0)
    parsed_rows = int(comp.get("parsed_rows") or 0)
    _ = (rejected_rows, parsed_rows)
    # Duplicate provider IDs / critical rejection markers
    for r in primary_block.get("conflicts") or []:
        return False, "provider_conflict"
    return True, None


def sync_fixtures(
    fetch: bool = False,
    matches: pd.DataFrame | None = None,
    store_path: str | Path | None = None,
    state_path: str | Path | None = None,
    raw_dir: str | Path | None = None,
    now: str | None = None,
    source_commit_sha: str | None = None,
    degraded_scope_sufficient: bool | None = None,
    allow_secondary: bool = False,
    now_london: pd.Timestamp | None = None,
) -> dict:
    """Synchronise the fixture store. Never raises for provider failures.

    Sole production provider: football-data.org v4. OpenFootball is never used as
    an automatic production fallback. Fail-closed: incomplete/invalid/failed
    provider responses do not publish store changes and do not advance
    last-successful-sync metadata.
    """
    started = now or _now()
    store = _store_path(store_path)
    state_file = _state_path(state_path)
    from src.data import processing

    previous_state = load_state(state_file)
    matches = matches if matches is not None else processing.load_processed()
    cutoff = pd.Timestamp(matches["date"].max()).normalize() if matches is not None and len(matches) else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()

    existing_frame = load_store(store)
    if existing_frame is None and store.exists():
        try:
            legacy = pd.read_csv(store)
            existing_frame = None
            existing = _records(legacy, started)
        except Exception:
            existing = []
    else:
        existing = _records(existing_frame, started)

    try:
        incoming, rejected, sources, skipped = collect_sources(fetch, cutoff, raw_dir, allow_secondary=allow_secondary)
    except Exception as exc:  # defensive
        incoming, rejected = [], []
        sources = {"all": {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}}
        skipped = 0

    primary_block = sources.get(fixture_providers.PRIMARY_PROVIDER) if isinstance(sources, dict) else None
    available = [name for name, block in sources.items()
                 if name != "_strategy" and isinstance(block, dict)
                 and block.get("status") in ("downloaded", "cached")]
    complete_ok, complete_reason = _validate_primary_completeness(primary_block or {}, incoming)
    if not available or not complete_ok:
        view = upcoming(matches=matches, store_path=store, now_london=now_london)
        payload = {
            "started_at": started,
            "finished_at": _now(),
            "ok": False,
            "status": "failed",
            "sources": sources,
            "counts": {"new": 0, "updated": 0, "unchanged": 0, "postponed": 0,
                       "cancelled": 0, "completed": 0, "retained": 0,
                       "duplicates": 0, "rejected": 0},
            "historical_skipped": skipped,
            "store_rows": len(existing),
            "upcoming_rows": int(len(view)),
            "store_changed": False,
            "rejected": rejected[:20],
            "error": f"{complete_reason or 'no fixture provider available'}; existing store preserved",
        }
        payload = sync_contract.build_sync_contract(
            payload,
            store_path=store,
            state_path=None,
            previous_state=previous_state,
            source_commit_sha=source_commit_sha,
            degraded_scope_sufficient=degraded_scope_sufficient,
        )
        _write_state(state_file, payload)
        log.error("Fixture sync failed: %s", payload.get("error"))
        return payload

    frame, counts, merge_rejected, history_events = _merge(existing, incoming, matches, started)
    rejected = rejected + merge_rejected
    counts["rejected"] = len(rejected)

    # Completeness: if merge produced no rows from a non-empty validated payload, fail closed.
    if len(frame) == 0 and len(incoming) > 0:
        view = upcoming(matches=matches, store_path=store, now_london=now_london)
        payload = {
            "started_at": started, "finished_at": _now(), "ok": False, "status": "failed",
            "sources": sources, "counts": counts, "historical_skipped": skipped,
            "store_rows": len(existing), "upcoming_rows": int(len(view)),
            "store_changed": False, "rejected": rejected[:20],
            "error": "merge_produced_empty_store; existing store preserved",
        }
        payload = sync_contract.build_sync_contract(payload, store_path=store, state_path=None,
            previous_state=previous_state, source_commit_sha=source_commit_sha,
            degraded_scope_sufficient=degraded_scope_sufficient)
        _write_state(state_file, payload)
        return payload

    before = store.read_bytes() if store.exists() else b""
    _write_store(store, frame)
    after = store.read_bytes() if store.exists() else b""
    changed = before != after
    try:
        append_schedule_history(history_events)
        payload_history_warning = None
    except Exception as exc:
        log.warning("schedule history append failed after store write: %s", exc)
        payload_history_warning = f"schedule_history_append_failed:{type(exc).__name__}"

    view = upcoming(matches=matches, store_path=store, now_london=now_london)
    provider_blocks = [v for k, v in sources.items() if k != "_strategy" and isinstance(v, dict)]
    partial = any(block.get("status") not in ("downloaded", "cached") for block in provider_blocks)
    payload = {
        "started_at": started,
        "finished_at": _now(),
        "ok": True,
        "status": "partial" if partial else "ok",
        "sources": sources,
        "counts": counts,
        "historical_skipped": skipped,
        "store_rows": int(len(frame)),
        "upcoming_rows": int(len(view)),
        "store_changed": bool(changed),
        "rejected": rejected[:20],
    }
    if payload_history_warning:
        payload["schedule_history_warning"] = payload_history_warning
    payload = sync_contract.build_sync_contract(
        payload,
        store_path=store,
        state_path=None,
        previous_state=previous_state,
        source_commit_sha=source_commit_sha,
        degraded_scope_sufficient=degraded_scope_sufficient,
    )
    _write_state(state_file, payload)
    log.info("Fixture sync %s: new=%d updated=%d unchanged=%d retained=%d postponed=%d cancelled=%d rejected=%d (store %d, upcoming %d)",
             payload["status"], counts["new"], counts["updated"], counts["unchanged"], counts["retained"],
             counts["postponed"], counts["cancelled"], counts["rejected"], payload["store_rows"], payload["upcoming_rows"])
    return payload


def _write_store(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    # Explicit LF keeps the store byte-identical on Windows and Linux, so an
    # unchanged sync never produces a line-ending-only commit.
    frame.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)


def _write_state(path: Path, run: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            history = payload.get("history", [])
        except (json.JSONDecodeError, AttributeError):
            history = []
    payload = {"last_run": run, "history": (history + [run])[-60:]}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load_state(path: str | Path | None = None) -> dict:
    state = _state_path(path)
    if not state.exists():
        return {}
    try:
        return json.loads(state.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


# --------------------------------------------------------------------------
# Handoff emission (Phase 4)
# --------------------------------------------------------------------------
def _producer_identity_from_env(args: argparse.Namespace | None = None) -> dict[str, object]:
    """Build producer/run identity from explicit args and GitHub Actions env.

    Only non-secret workflow metadata is recorded. Downstream verification must
    bind these values against trusted workflow_run event metadata (never trust
    handoff fields alone).
    """

    def pick(arg_name: str, *env_names: str):
        if args is not None and getattr(args, arg_name, None) not in (None, ""):
            return getattr(args, arg_name)
        for name in env_names:
            val = os.environ.get(name)
            if val not in (None, ""):
                return val
        return None

    ref = pick("producer_ref", "GITHUB_REF")
    head_branch = pick("producer_head_branch", "GITHUB_HEAD_REF", "GITHUB_REF_NAME")
    # For workflow_run/push on default branch, GITHUB_REF_NAME is the branch.
    if head_branch is None and isinstance(ref, str) and ref.startswith("refs/heads/"):
        head_branch = ref.split("/", 2)[-1]

    identity = {
        "repository": pick("producer_repository", "GITHUB_REPOSITORY"),
        "workflow_name": pick("producer_workflow_name", "GITHUB_WORKFLOW"),
        "workflow_id": pick("producer_workflow_id", "GITHUB_WORKFLOW_REF"),
        "run_id": pick("producer_run_id", "GITHUB_RUN_ID"),
        "run_attempt": pick("producer_run_attempt", "GITHUB_RUN_ATTEMPT"),
        "run_number": pick("producer_run_number", "GITHUB_RUN_NUMBER"),
        "event_name": pick("producer_event_name", "GITHUB_EVENT_NAME"),
        "head_branch": head_branch,
        "ref": ref,
        "head_sha": pick("producer_head_sha", "GITHUB_SHA"),
        "conclusion": pick("producer_conclusion"),
        "actor": pick("producer_actor", "GITHUB_ACTOR"),
        "committed_head_sha": pick("producer_committed_head_sha"),
        "publication_status": pick("producer_publication_status"),
    }
    # Remove nulls to keep payload compact; verifier treats missing expected fields
    # as unverifiable when required.
    return {k: v for k, v in identity.items() if v is not None}


# --------------------------------------------------------------------------
# Upcoming view (consumed by the prediction engine)
# --------------------------------------------------------------------------
def _fixture_london_dt(row: pd.Series) -> pd.Timestamp | None:
    """Best-effort London-aware kickoff datetime for ordering/selection."""
    date = row.get("date")
    if pd.isna(date):
        return None
    time = _normalise_time(row.get("time"))
    try:
        if time:
            return pd.Timestamp(f"{pd.Timestamp(date).date()} {time}")
        return pd.Timestamp(f"{pd.Timestamp(date).date()} 23:59")
    except Exception:
        return None


def upcoming(matches: pd.DataFrame | None = None,
             store_path: str | Path | None = None,
             store_frame: pd.DataFrame | None = None,
             now_london: pd.Timestamp | None = None) -> pd.DataFrame:
    """Return the actual next upcoming playable matchweek from authoritative store.

    Selection uses real current time in Europe/London, not completed-match cutoff
    and not predictions. TBC kickoffs are kept (never fabricated) and treated
    conservatively for same-day selection.
    """
    frame = store_frame if store_frame is not None else load_store(store_path)
    if frame is None or len(frame) == 0:
        return _empty_store()

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    try:
        from zoneinfo import ZoneInfo
        now_ldn = now_london if now_london is not None else pd.Timestamp(datetime.now(ZoneInfo("Europe/London")).replace(tzinfo=None))
    except Exception:
        now_ldn = now_london if now_london is not None else pd.Timestamp.now()

    cand = frame[frame["status"].isin(UPCOMING_STATUSES) & frame["date"].notna()].copy()
    if len(cand) == 0:
        return _empty_store()
    cand["_kickoff_sort"] = cand.apply(_fixture_london_dt, axis=1)
    cand = cand[cand["_kickoff_sort"].notna() & (cand["_kickoff_sort"] >= now_ldn - pd.Timedelta(hours=6))].copy()
    if len(cand) == 0:
        return _empty_store()

    weeks = pd.to_numeric(cand["matchweek"], errors="coerce")
    known = cand[weeks.notna()].copy()
    if len(known):
        target = int(pd.to_numeric(known["matchweek"], errors="coerce").min())
        selected = cand[pd.to_numeric(cand["matchweek"], errors="coerce") == target].copy()
    else:
        horizon = cand["_kickoff_sort"].min() + pd.Timedelta(days=6)
        selected = cand[cand["_kickoff_sort"] <= horizon].copy()

    selected = selected.sort_values(["date", "time", "home_team"], kind="mergesort").reset_index(drop=True)
    selected["match_id"] = (selected["date"].dt.strftime("%Y-%m-%d") + "_"
                            + selected["home_team"] + "_" + selected["away_team"])
    return selected[list(STORE_COLUMNS)]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synchronise upcoming EPL fixtures into data/fixtures/upcoming.csv")
    parser.add_argument("--fetch", action="store_true",
                        help="download the provider feeds before syncing")
    parser.add_argument("--json", action="store_true", help="print the full run payload")
    parser.add_argument("--store-path", help="override fixture store path (test/advanced use)")
    parser.add_argument("--state-path", help="override sync state path (test/advanced use)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    store = _store_path(args.store_path)
    state_file = _state_path(args.state_path)
    result = sync_fixtures(fetch=args.fetch, store_path=store, state_path=state_file)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        counts = result.get("counts", {})
        print(json.dumps({
            "status": result.get("status"),
            "new": counts.get("new", 0), "updated": counts.get("updated", 0),
            "unchanged": counts.get("unchanged", 0), "postponed": counts.get("postponed", 0),
            "cancelled": counts.get("cancelled", 0), "completed": counts.get("completed", 0),
            "retained": counts.get("retained", 0), "rejected": counts.get("rejected", 0),
            "store_rows": result.get("store_rows", 0),
            "upcoming_rows": result.get("upcoming_rows", 0),
            "store_changed": result.get("store_changed", False),
        }, indent=2))
    return 0 if result.get("ok") else 1



if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
