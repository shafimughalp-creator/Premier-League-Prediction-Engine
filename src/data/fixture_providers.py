"""Provider interfaces and adapters for fixture synchronization.

Primary: football-data.org Free API v4 (sole production provider).
OpenFootball adapter retained for comparison/diagnostics only; NOT automatic production fallback.

Design goals:
- Deterministic provider adapters with explicit status/provenance.
- No credentials stored in code; token read from env/explicit arg only.
- No secret values in logs/errors/provenance.
- Normalized fixture records compatible with ``src.data.fixture_sync`` store schema.
- Fail-closed behavior for malformed/conflicting/unusable/incomplete provider data.
- Bounded retries, HTTP 429 Retry-After support, exponential backoff with jitter.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger(__name__)

USER_AGENT = "EPL-Intelligence/1.0"
DEFAULT_TIMEOUT = 30
PRIMARY_PROVIDER = "football-data-org"
SECONDARY_PROVIDER = "openfootball"
LEGACY_FOOTBALL_DATA_UK = "football-data"
PROVIDER_ORDER = (PRIMARY_PROVIDER, SECONDARY_PROVIDER)

MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.0
BACKOFF_MAX_SECONDS = 30.0
MAX_RETRY_AFTER_SECONDS = 60.0
MAX_FETCH_SECONDS = 90.0

ODDS_COLUMNS = (
    "mkt_home", "mkt_draw", "mkt_away", "mkt_overround", "mkt_disp_home",
    "mkt_disp_draw", "mkt_disp_away", "mkt_books", "mkt_balance",
    "mkt_favourite", "mkt_entropy", "odds_home", "odds_draw", "odds_away",
)


class ProviderFetchError(RuntimeError):
    """Provider request or transport failure."""


class ProviderPayloadError(RuntimeError):
    """Provider payload missing, malformed, or structurally unusable."""


class ProviderRateLimitError(ProviderFetchError):
    """Provider rate limit / 429 exhaustion."""


@dataclass
class ProviderResult:
    provider: str
    role: str  # "primary" | "secondary" | "legacy"
    status: str  # downloaded|cached|missing|failed|skipped|rate_limited
    rows: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    skipped: int = 0
    detail: str | None = None
    url: str | None = None
    fetched_at: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    completeness: dict[str, Any] = field(default_factory=dict)

    def status_block(self) -> dict[str, Any]:
        block: dict[str, Any] = {
            "status": self.status,
            "rows": int(len(self.rows)),
            "role": self.role,
            "provider": self.provider,
        }
        if self.url:
            block["url"] = self.url
        if self.detail:
            block["detail"] = _redact_secret(self.detail)
        if self.fetched_at:
            block["fetched_at"] = self.fetched_at
        if self.conflicts:
            block["conflicts"] = list(self.conflicts)
        if self.completeness:
            block["completeness"] = dict(self.completeness)
        block.update({k: v for k, v in self.provenance.items() if k not in block})
        return block


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_SECRET_PATTERNS = [
    re.compile(r"(X-Auth-Token[\"']?\s*[:=]\s*[\"']?)([^\"'\s,}]+)", re.I),
    re.compile(r"(token[\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9_\-]{16,})", re.I),
]


def _redact_secret(text: Any) -> str:
    s = str(text)
    for pat in _SECRET_PATTERNS:
        s = pat.sub(r"\1[REDACTED]", s)
    return s


def _retry_after_seconds(headers: Any) -> float | None:
    if headers is None:
        return None
    try:
        value = headers.get("Retry-After")
    except Exception:
        value = None
    if value is None:
        return None
    try:
        seconds = float(str(value).strip())
    except Exception:
        return None
    if seconds < 0:
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def _http_get_json(
    url: str,
    headers: Mapping[str, str] | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    *,
    max_retries: int = MAX_RETRIES,
    backoff_base: float = BACKOFF_BASE_SECONDS,
    backoff_max: float = BACKOFF_MAX_SECONDS,
    max_elapsed: float = MAX_FETCH_SECONDS,
    sleeper: Any = time.sleep,
    randomizer: Any = random.random,
) -> tuple[Any, dict[str, Any]]:
    """GET JSON with bounded retries, 429 Retry-After, and exponential backoff+jitter.

    Returns (payload, metadata). Never raises exceptions containing secret values.
    """
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(dict(headers))

    started = time.monotonic()
    attempts = 0
    last_error: str | None = None
    meta: dict[str, Any] = {"attempts": 0, "rate_limited": False}

    while True:
        attempts += 1
        meta["attempts"] = attempts
        elapsed = time.monotonic() - started
        if elapsed > max_elapsed:
            raise ProviderFetchError(last_error or f"request_timeout_exceeded: {url}")
        remaining = max(1.0, max_elapsed - elapsed)
        req_timeout = min(timeout, remaining)
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                raw = resp.read()
                resp_headers = getattr(resp, "headers", None)
                meta["status_code"] = getattr(resp, "status", 200)
                try:
                    meta["x_requests_available"] = resp_headers.get("X-Requests-Available-Minute") if resp_headers else None
                except Exception:
                    pass
            try:
                return json.loads(raw.decode("utf-8")), meta
            except Exception as exc:
                raise ProviderPayloadError(f"Invalid JSON payload from {url}") from exc
        except urllib.error.HTTPError as exc:
            status = getattr(exc, "code", None)
            meta["status_code"] = status
            last_error = f"HTTP {status} for {url}"
            retry_after = _retry_after_seconds(getattr(exc, "headers", None))
            retryable = status == 429 or (isinstance(status, int) and 500 <= status < 600)
            if not retryable or attempts > max_retries:
                if status == 429:
                    meta["rate_limited"] = True
                    raise ProviderRateLimitError(last_error)
                raise ProviderFetchError(last_error)
            delay = retry_after if retry_after is not None else min(backoff_max, backoff_base * (2 ** (attempts - 1)))
            delay = min(delay, max(0.0, max_elapsed - (time.monotonic() - started)))
            delay = delay + (float(randomizer()) * 0.25)
            meta["last_retry_delay_s"] = round(delay, 3)
            if delay > 0:
                sleeper(delay)
            continue
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = f"{type(exc).__name__}"
            if attempts > max_retries:
                raise ProviderFetchError(f"{last_error}: request failed for {url}") from exc
            delay = min(backoff_max, backoff_base * (2 ** (attempts - 1))) + (float(randomizer()) * 0.25)
            delay = min(delay, max(0.0, max_elapsed - (time.monotonic() - started)))
            meta["last_retry_delay_s"] = round(delay, 3)
            if delay > 0:
                sleeper(delay)
            continue

def _safe_read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProviderPayloadError(f"Invalid cached JSON: {path}") from exc


def _safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except Exception as exc:
        raise ProviderPayloadError(f"Invalid cached CSV: {path}") from exc


def _normalize_team_name(name: object) -> str:
    from src.data import processing
    return processing.normalize_team(name)


def _normalize_time(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat", "tbc", "tbd"}:
        return None
    text = text.replace(".", ":")
    m = re.match(r"^(\d{1,2}):(\d{2})(?::\d{2})?$", text)
    if not m:
        return None
    hour, minute = int(m.group(1)), int(m.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return f"{hour:02d}:{minute:02d}"


def _parse_provider_datetime(value: object) -> tuple[pd.Timestamp, str | None, str]:
    """Parse provider datetime/date+time deterministically.

    Returns (date_normalized, time_hhmm_or_none, timezone_label).
    """
    tz = "Europe/London"
    if value is None:
        return pd.NaT, None, tz
    if isinstance(value, (pd.Timestamp, datetime)):
        ts = pd.Timestamp(value)
        try:
            if ts.tzinfo is not None:
                ts = ts.tz_convert("Europe/London")
        except Exception:
            pass
        date = pd.Timestamp(ts.date())
        time = _normalize_time(ts.strftime("%H:%M"))
        return date, time, tz
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat"}:
        return pd.NaT, None, tz
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            parsed_date = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
        except Exception:
            parsed_date = pd.NaT
        if pd.notna(parsed_date):
            return pd.Timestamp(parsed_date).normalize(), None, tz

    has_time_component = ("T" in text) or (":" in text)
    if has_time_component:
        try:
            ts = pd.to_datetime(text, utc=True, errors="raise")
            ts_local = ts.tz_convert("Europe/London")
            return pd.Timestamp(ts_local.date()), _normalize_time(ts_local.strftime("%H:%M")), tz
        except Exception:
            pass
    try:
        parsed = pd.to_datetime(text, format="ISO8601", errors="coerce")
    except Exception:
        parsed = pd.NaT
    if pd.isna(parsed):
        try:
            parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
        except Exception:
            parsed = pd.NaT
    if pd.isna(parsed):
        return pd.NaT, None, tz
    if not has_time_component:
        return pd.Timestamp(parsed).normalize(), None, tz
    return pd.Timestamp(parsed).normalize(), _normalize_time(pd.Timestamp(parsed).strftime("%H:%M")), tz


def _season_code_for_date(date: pd.Timestamp) -> str:
    if pd.isna(date):
        return config.CURRENT_SEASON
    start = date.year if date.month >= 7 else date.year - 1
    label = f"{start}/{str(start + 1)[-2:]}"
    for code, season_label in config.SEASONS.items():
        if season_label == label:
            return code
    return config.CURRENT_SEASON


def _empty_odds() -> dict[str, Any]:
    return {c: np.nan for c in ODDS_COLUMNS}


def canonical_fixture(
    *,
    home_team: str,
    away_team: str,
    date: pd.Timestamp,
    time: str | None,
    status: str,
    source: str,
    round_value: Any = None,
    season_code: str | None = None,
    timezone_label: str = "Europe/London",
    odds: Mapping[str, Any] | None = None,
    provider_fixture_id: Any = None,
    kickoff_utc: str | None = None,
) -> dict[str, Any]:
    season_code = season_code or _season_code_for_date(date)
    row = {
        "date": pd.Timestamp(date).normalize() if pd.notna(date) else pd.NaT,
        "time": _normalize_time(time),
        "timezone": timezone_label or "Europe/London",
        "home_team": home_team,
        "away_team": away_team,
        "source": source,
        "round": round_value,
        "status": status,
        "season_code": str(season_code),
        **_empty_odds(),
    }
    if odds:
        for k, v in odds.items():
            if k in ODDS_COLUMNS:
                row[k] = v
    if provider_fixture_id is not None:
        row["provider_fixture_id"] = str(provider_fixture_id)
    if kickoff_utc:
        row["kickoff_utc"] = str(kickoff_utc)
    return row


def fixture_identity_key(row: Mapping[str, Any]) -> str:
    sc = str(row.get("season_code") or _season_code_for_date(row.get("date", pd.NaT)))
    return f"{sc}:{row.get('home_team','')}:{row.get('away_team','')}"


def _status_from_football_data_org(status: object) -> str | None:
    raw = str(status or "").strip().upper()
    mapping = {
        "SCHEDULED": "scheduled",
        "TIMED": "scheduled",
        "POSTPONED": "postponed",
        "SUSPENDED": "postponed",
        "CANCELLED": "cancelled",
        "CANCELED": "cancelled",
        "AWARDED": "completed",
        "FINISHED": "completed",
        "IN_PLAY": "completed",
        "PAUSED": "completed",
    }
    return mapping.get(raw)

def _status_from_openfootball(match: Mapping[str, Any]) -> str:
    raw = str(match.get("status") or "").strip().lower()
    if match.get("canceled") or match.get("cancelled") or raw in {"cancelled", "canceled", "abandoned"}:
        return "cancelled"
    if raw in {"postponed", "pp", "pst", "suspended"}:
        return "postponed"
    if match.get("score"):
        return "completed"
    if not match.get("date"):
        return "postponed"
    return "scheduled"


def _parse_openfootball_payload(payload: Any, cutoff: pd.Timestamp) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    if not isinstance(payload, dict) or not isinstance(payload.get("matches"), list):
        raise ProviderPayloadError("openfootball payload has no 'matches' list")
    rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    skipped = 0
    for match in payload["matches"]:
        if not isinstance(match, dict):
            rejected.append({"source": SECONDARY_PROVIDER, "reason": "match is not an object"})
            continue
        status = _status_from_openfootball(match)
        if status == "completed":
            skipped += 1
            continue
        date, time, tz = _parse_provider_datetime(match.get("date"))
        home = _normalize_team_name(match.get("team1"))
        away = _normalize_team_name(match.get("team2"))
        if not home or not away:
            rejected.append({"source": SECONDARY_PROVIDER, "home": home, "away": away, "reason": "missing team"})
            continue
        if home == away:
            rejected.append({"source": SECONDARY_PROVIDER, "home": home, "away": away, "reason": "identical home and away team"})
            continue
        if pd.notna(date) and date <= cutoff:
            skipped += 1
            continue
        time = _normalize_time(match.get("time")) or time
        rows.append(canonical_fixture(
            home_team=home, away_team=away, date=date, time=time, status=status,
            source="openfootball schedule", round_value=match.get("round"), timezone_label=tz,
        ))
    return rows, rejected, skipped


def _parse_football_data_uk_csv(frame: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    required = {"Div", "Date", "HomeTeam", "AwayTeam"}
    missing = required - set(frame.columns)
    if missing:
        raise ProviderPayloadError(f"football-data.co.uk feed missing columns: {sorted(missing)}")
    from src.data import processing
    rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    skipped = 0
    feed = frame[frame["Div"].astype(str).str.strip().str.upper() == "E0"]
    for _, source_row in feed.iterrows():
        date = pd.NaT
        if hasattr(processing, "_parse_date"):
            try:
                date = processing._parse_date(source_row.get("Date"))
            except Exception:
                date = pd.NaT
        if pd.isna(date):
            date, _, _ = _parse_provider_datetime(source_row.get("Date"))
        home = _normalize_team_name(source_row.get("HomeTeam"))
        away = _normalize_team_name(source_row.get("AwayTeam"))
        if pd.isna(date):
            rejected.append({"source": LEGACY_FOOTBALL_DATA_UK, "home": home, "away": away, "reason": "unparseable date"})
            continue
        if date <= cutoff:
            skipped += 1
            continue
        try:
            odds = processing._fixture_odds(source_row)
        except Exception:
            odds = _empty_odds()
        rows.append(canonical_fixture(
            home_team=home, away_team=away, date=date, time=_normalize_time(source_row.get("Time")),
            status="scheduled", source="football-data fixtures", round_value=None, odds=odds,
        ))
    return rows, rejected, skipped


def _extract_team_name(team_obj: Any) -> Any:
    if isinstance(team_obj, dict):
        name = team_obj.get("name")
        if name is None:
            name = team_obj.get("shortName") or team_obj.get("tla")
        return name
    return team_obj


def _parse_football_data_org_v4(payload: Any, cutoff: pd.Timestamp) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, dict[str, Any]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("matches"), list):
        raise ProviderPayloadError("football-data.org v4 payload has no 'matches' list")
    rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    skipped = 0
    completeness: dict[str, Any] = {
        "payload_match_count": len(payload.get("matches") or []),
        "result_set": payload.get("resultSet") if isinstance(payload.get("resultSet"), dict) else None,
        "competition": (payload.get("competition") or {}).get("code") if isinstance(payload.get("competition"), dict) else None,
        "filters": payload.get("filters") if isinstance(payload.get("filters"), dict) else None,
    }
    match_ids: set[str] = set()
    for match in payload["matches"]:
        if not isinstance(match, dict):
            rejected.append({"source": PRIMARY_PROVIDER, "reason": "match is not an object"})
            continue
        mid = match.get("id")
        if mid is not None:
            mid_s = str(mid)
            if mid_s in match_ids:
                rejected.append({"source": PRIMARY_PROVIDER, "reason": "duplicate provider match id", "provider_match_id": mid_s})
                continue
            match_ids.add(mid_s)
        status = _status_from_football_data_org(match.get("status"))
        if status is None:
            rejected.append({"source": PRIMARY_PROVIDER, "reason": f"unsupported status: {match.get('status')}", "provider_match_id": mid})
            continue
        utc_date_raw = match.get("utcDate")
        date, time, tz = _parse_provider_datetime(utc_date_raw)
        home = _normalize_team_name(_extract_team_name(match.get("homeTeam")))
        away = _normalize_team_name(_extract_team_name(match.get("awayTeam")))
        if not home or not away:
            rejected.append({"source": PRIMARY_PROVIDER, "home": home, "away": away, "reason": "missing team", "provider_match_id": mid})
            continue
        if home == away:
            rejected.append({"source": PRIMARY_PROVIDER, "home": home, "away": away, "reason": "identical home and away team", "provider_match_id": mid})
            continue
        matchday = match.get("matchday")
        if matchday is not None:
            try:
                md_int = int(matchday)
                if md_int <= 0:
                    raise ValueError
            except Exception:
                rejected.append({"source": PRIMARY_PROVIDER, "home": home, "away": away, "reason": "invalid matchday", "provider_match_id": mid})
                continue
        if status == "completed":
            skipped += 1
            # keep completed rows out of upcoming store but do not fail payload
            continue
        if pd.notna(date) and date <= cutoff:
            skipped += 1
            continue
        round_value = f"Matchday {int(matchday)}" if matchday not in (None, "") else match.get("stage")
        season = match.get("season") if isinstance(match.get("season"), dict) else {}
        season_code = None
        start_date = season.get("startDate")
        if isinstance(start_date, str) and len(start_date) >= 4 and start_date[:4].isdigit():
            start_year = int(start_date[:4])
            label = f"{start_year}/{str(start_year + 1)[-2:]}"
            for code, slabel in config.SEASONS.items():
                if slabel == label:
                    season_code = code
                    break
        kickoff_utc = None
        if utc_date_raw:
            try:
                ts = pd.to_datetime(utc_date_raw, utc=True, errors="coerce")
                if pd.notna(ts):
                    kickoff_utc = ts.isoformat().replace("+00:00", "Z")
            except Exception:
                kickoff_utc = str(utc_date_raw)
        rows.append(canonical_fixture(
            home_team=home, away_team=away, date=date, time=time, status=status,
            source="football-data.org v4", round_value=round_value, season_code=season_code,
            timezone_label=tz, provider_fixture_id=match.get("id"), kickoff_utc=kickoff_utc,
        ))
    completeness["parsed_rows"] = len(rows)
    completeness["rejected_rows"] = len(rejected)
    completeness["skipped_completed_or_past"] = skipped
    completeness["unique_provider_ids"] = len(match_ids)
    return rows, rejected, skipped, completeness

def _v4_completeness_ok(payload: dict[str, Any], all_matches: list[dict[str, Any]]) -> tuple[bool, str | None, dict[str, Any]]:
    rs = payload.get("resultSet") if isinstance(payload.get("resultSet"), dict) else {}
    count = rs.get("count")
    total = rs.get("played")  # not completeness; count is usually returned matches
    # football-data v4 resultSet: {count, first, last, played}
    meta = {
        "resultSet_count": count,
        "resultSet_first": rs.get("first"),
        "resultSet_last": rs.get("last"),
        "resultSet_played": rs.get("played"),
        "matches_len": len(all_matches),
    }
    if isinstance(count, int) and count != len(all_matches):
        return False, f"incomplete_result_set:count={count} actual={len(all_matches)}", meta
    # basic sanity
    if len(all_matches) == 0:
        return False, "empty_matches", meta
    return True, None, meta


def fetch_openfootball(*, fetch: bool, cutoff: pd.Timestamp, raw_dir: Path) -> ProviderResult:
    season_label = config.SEASONS.get(config.CURRENT_SEASON, "2026/27")
    openfootball_season = season_label.replace("/", "-")
    path = raw_dir / f"openfootball_{openfootball_season}.json"
    url = f"{config.OPENFOOTBALL_BASE}/{openfootball_season}/en.1.json"
    result = ProviderResult(provider=SECONDARY_PROVIDER, role="secondary", status="missing", url=url)
    try:
        if fetch:
            payload, meta = _http_get_json(url)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            result.status = "downloaded"
            result.fetched_at = _now()
            result.provenance["cache_path"] = str(path)
            result.provenance["http"] = meta
        else:
            if not path.exists():
                result.status = "missing"
                return result
            payload = _safe_read_json(path)
            result.status = "cached"
            result.provenance["cache_path"] = str(path)
        rows, rejected, skipped = _parse_openfootball_payload(payload, cutoff)
        result.rows = rows
        result.rejected = rejected
        result.skipped = skipped
        return result
    except ProviderPayloadError as exc:
        result.status = "failed"
        result.detail = _redact_secret(f"{type(exc).__name__}: {exc}")
        result.rows = []
        return result
    except (ProviderFetchError, ProviderRateLimitError) as exc:
        if path.exists():
            try:
                payload = _safe_read_json(path)
                rows, rejected, skipped = _parse_openfootball_payload(payload, cutoff)
                result.status = "cached"
                result.rows = rows
                result.rejected = rejected
                result.skipped = skipped
                result.detail = _redact_secret(f"fetch_failed_using_cache: {type(exc).__name__}")
                result.provenance["cache_path"] = str(path)
                return result
            except Exception as cache_exc:
                result.status = "failed"
                result.detail = _redact_secret(f"{type(exc).__name__}; cache_unusable: {type(cache_exc).__name__}")
                return result
        result.status = "rate_limited" if isinstance(exc, ProviderRateLimitError) else "failed"
        result.detail = _redact_secret(f"{type(exc).__name__}")
        return result
    except Exception as exc:
        result.status = "failed"
        result.detail = _redact_secret(f"{type(exc).__name__}: {exc}")
        return result


def fetch_football_data_org_v4(
    *,
    fetch: bool,
    cutoff: pd.Timestamp,
    raw_dir: Path,
    token: str | None = None,
    competition: str = "PL",
    season: int | None = None,
) -> ProviderResult:
    token = token if token is not None else os.environ.get("FOOTBALL_DATA_ORG_TOKEN")
    base = getattr(config, "FOOTBALL_DATA_ORG_BASE", "https://api.football-data.org/v4")
    season_label = config.SEASONS.get(config.CURRENT_SEASON, "2026/27")
    if season is None:
        try:
            season = int(season_label.split("/")[0])
        except Exception:
            season = None
    cache_name = f"football_data_org_{competition}_{season_label.replace('/', '-')}.json"
    path = raw_dir / cache_name
    params = {}
    if season is not None:
        params["season"] = str(season)
    q = urllib.parse.urlencode(params)
    url = f"{base.rstrip('/')}/competitions/{urllib.parse.quote(competition)}/matches" + (f"?{q}" if q else "")
    result = ProviderResult(provider=PRIMARY_PROVIDER, role="primary", status="missing", url=url)

    def _use_cache(reason: str, status: str = "cached") -> ProviderResult | None:
        if not path.exists():
            return None
        try:
            payload = _safe_read_json(path)
            rows, rejected, skipped, completeness = _parse_football_data_org_v4(payload, cutoff)
            result.status = status
            result.rows = rows
            result.rejected = rejected
            result.skipped = skipped
            result.completeness = completeness
            result.detail = _redact_secret(reason)
            result.provenance["cache_path"] = str(path)
            result.provenance["token_configured"] = bool(token)
            return result
        except Exception as exc:
            result.status = "failed"
            result.detail = _redact_secret(f"{reason}; cache_unusable: {type(exc).__name__}")
            return result

    if not token and fetch:
        result.detail = "missing_api_token"
        result.provenance["token_configured"] = False
        cached = _use_cache("missing_api_token; using_cache")
        return cached if cached is not None else result

    try:
        if fetch:
            headers = {"X-Auth-Token": token} if token else None
            payload, http_meta = _http_get_json(url, headers=headers)
            if not isinstance(payload, dict) or not isinstance(payload.get("matches"), list):
                raise ProviderPayloadError("football-data.org v4 payload has no 'matches' list")
            all_matches = list(payload.get("matches") or [])
            # Pagination safety: v4 usually returns full competition matches; if resultSet indicates mismatch, fail closed.
            ok, why, rs_meta = _v4_completeness_ok(payload, all_matches)
            result.provenance["http"] = http_meta
            result.provenance["resultSet"] = rs_meta
            if not ok:
                raise ProviderPayloadError(why or "incomplete_response")
            # store full payload as-is
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            result.status = "downloaded"
            result.fetched_at = _now()
            result.provenance["cache_path"] = str(path)
            result.provenance["token_configured"] = bool(token)
        else:
            if not path.exists():
                result.status = "missing"
                result.provenance["token_configured"] = bool(token)
                return result
            payload = _safe_read_json(path)
            result.status = "cached"
            result.provenance["cache_path"] = str(path)
            result.provenance["token_configured"] = bool(token)

        rows, rejected, skipped, completeness = _parse_football_data_org_v4(payload, cutoff)
        ok, why, rs_meta = _v4_completeness_ok(payload, payload.get("matches") if isinstance(payload, dict) else [])
        completeness["resultSet_check"] = rs_meta
        completeness["resultSet_ok"] = ok
        completeness["resultSet_reason"] = why
        result.rows = rows
        result.rejected = rejected
        result.skipped = skipped
        result.completeness = completeness
        if not ok:
            result.status = "failed"
            result.detail = why or "incomplete_response"
            result.rows = []
        return result
    except ProviderPayloadError as exc:
        result.status = "failed"
        result.detail = _redact_secret(f"{type(exc).__name__}: {exc}")
        result.rows = []
        return result
    except ProviderRateLimitError as exc:
        cached = _use_cache(f"rate_limited: {type(exc).__name__}", status="cached")
        if cached is not None:
            cached.provenance["rate_limited_fetch"] = True
            return cached
        result.status = "rate_limited"
        result.detail = _redact_secret(f"{type(exc).__name__}")
        return result
    except ProviderFetchError as exc:
        cached = _use_cache(f"fetch_failed_using_cache: {type(exc).__name__}", status="cached")
        if cached is not None:
            return cached
        result.status = "failed"
        result.detail = _redact_secret(f"{type(exc).__name__}")
        return result
    except Exception as exc:
        result.status = "failed"
        result.detail = _redact_secret(f"{type(exc).__name__}: {exc}")
        return result


def fetch_legacy_football_data_uk(*, fetch: bool, cutoff: pd.Timestamp, raw_dir: Path) -> ProviderResult:
    from src.data import acquisition
    path = raw_dir / "fixtures.csv"
    url = config.FIXTURES_URL
    result = ProviderResult(provider=LEGACY_FOOTBALL_DATA_UK, role="legacy", status="missing", url=url)
    try:
        if fetch:
            acquisition.download_fixtures(force=True)
            result.status = "downloaded"
            result.fetched_at = _now()
        else:
            result.status = "cached" if path.exists() else "missing"
        if not path.exists():
            result.status = "missing"
            return result
        frame = _safe_read_csv(path)
        rows, rejected, skipped = _parse_football_data_uk_csv(frame, cutoff)
        result.rows = rows
        result.rejected = rejected
        result.skipped = skipped
        result.provenance["cache_path"] = str(path)
        return result
    except ProviderPayloadError as exc:
        result.status = "failed"
        result.detail = _redact_secret(f"{type(exc).__name__}: {exc}")
        return result
    except Exception as exc:
        result.status = "failed"
        result.detail = _redact_secret(f"{type(exc).__name__}: {exc}")
        return result


def _row_conflicts(existing: Mapping[str, Any], incoming: Mapping[str, Any]) -> list[str]:
    conflicts: list[str] = []
    for field in ("date", "time", "status", "round", "matchweek", "home_team", "away_team", "season_code"):
        a, b = existing.get(field), incoming.get(field)
        if field == "date":
            try:
                if pd.isna(a) and pd.isna(b):
                    continue
                if pd.isna(a) or pd.isna(b):
                    conflicts.append(field)
                    continue
                if pd.Timestamp(a).normalize() != pd.Timestamp(b).normalize():
                    conflicts.append(field)
                continue
            except Exception:
                pass
        if a in (None, "", np.nan) and b in (None, "", np.nan):
            continue
        try:
            if pd.isna(a) and pd.isna(b):
                continue
        except Exception:
            pass
        if str(a) != str(b):
            conflicts.append(field)
    return conflicts


def apply_source_precedence(primary: ProviderResult, secondary: ProviderResult) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    incoming: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = list(primary.rejected) + list(secondary.rejected)
    conflicts: list[dict[str, Any]] = []
    primary_by_id: dict[str, dict[str, Any]] = {}
    for row in primary.rows:
        fid = fixture_identity_key(row)
        if fid in primary_by_id:
            rejected.append({"source": primary.provider, "fixture_id": fid, "reason": "duplicate fixture identity in primary provider"})
            continue
        primary_by_id[fid] = row
    for _, row in primary_by_id.items():
        incoming.append(dict(row))
    for row in secondary.rows:
        fid = fixture_identity_key(row)
        if fid in primary_by_id:
            diff = _row_conflicts(primary_by_id[fid], row)
            if diff:
                conflicts.append({
                    "fixture_id": fid,
                    "primary_provider": primary.provider,
                    "secondary_provider": secondary.provider,
                    "fields": diff,
                    "resolution": "primary_authoritative",
                })
            continue
        incoming.append(dict(row))
    summary = {
        "strategy": "primary_then_secondary_fallback_no_silent_merge",
        "primary_provider": primary.provider,
        "secondary_provider": secondary.provider,
        "primary_status": primary.status,
        "secondary_status": secondary.status,
        "primary_rows": len(primary.rows),
        "secondary_rows": len(secondary.rows),
        "selected_rows": len(incoming),
        "conflicts": conflicts,
    }
    return incoming, rejected, summary
