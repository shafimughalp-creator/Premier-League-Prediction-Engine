"""Synchronization outcome and provenance contract (Phase 2.1).

This module defines an additive, versioned contract for fixture synchronization
results so downstream phases can determine whether synchronization completed
safely and whether prediction may proceed.

Scope (Phase 2.1): targeted safety remediation of the existing
``sync_outcome_provenance/v1`` contract (validation strictness, NO_CHANGE
verification, degraded-safety rules, classification precedence, safe store
integrity handling, and provenance/validation clarity). It does not change
workflow triggers, providers, fixture lifecycle schemas, prediction logic,
snapshots, results, evaluation, dashboard, or models.

Definitions:
- ``source_commit_sha`` is a recorded/resolved source identity only when
  available; it is NOT verified fixture-data lineage.
- Recorded fixture-store hashes are integrity metadata; structural contract
  validation does not prove the current fixture store matches a recorded hash.
  Actual integrity verification must recompute the current store hash from the
  supplied path.
- Provider/data lineage is not independently proven by this contract.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

CONTRACT_VERSION = "sync_outcome_provenance/v1"
SUPPORTED_CONTRACT_VERSIONS = frozenset({CONTRACT_VERSION})

OUTCOME_SUCCESS_COMPLETE = "SUCCESS_COMPLETE"
OUTCOME_SUCCESS_DEGRADED = "SUCCESS_DEGRADED"
OUTCOME_NO_CHANGE = "NO_CHANGE"
OUTCOME_FAILURE = "FAILURE"
OUTCOME_CANCELLED = "CANCELLED"

SYNC_OUTCOMES = (
    OUTCOME_SUCCESS_COMPLETE,
    OUTCOME_SUCCESS_DEGRADED,
    OUTCOME_NO_CHANGE,
    OUTCOME_FAILURE,
    OUTCOME_CANCELLED,
)

# Strict 40-char git SHA format. Uppercase hex is accepted and normalized to
# lowercase for canonical storage/validation.
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_HASH64_RE = re.compile(r"^[0-9a-f]{64}$")

_CONTRACT_FIELDS = (
    "contract_version",
    "sync_outcome",
    "sync_completed",
    "prediction_safe",
    "source_commit_sha",
    "fixture_store_hashes",
    "provider_provenance",
    "prediction_safe_reasons",
)


class ContractValidationError(ValueError):
    """Raised when a sync contract record is malformed, incomplete, or invalid."""


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    errors: list[str]


@dataclass(frozen=True)
class StoreIntegrity:
    """Result of actual fixture-store integrity inspection (filesystem-backed)."""

    exists: bool
    readable: bool
    actual_hash: str | None
    expected_hash: str | None
    state: str  # "missing" | "unreadable" | "readable" | "unknown"
    matches: bool | None
    reasons: list[str]


def _dedupe_reasons(reasons: list[str]) -> list[str]:
    seen = set()
    out = []
    for r in reasons:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def _is_hex_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA_RE.fullmatch(value))


def _normalize_sha(value: str) -> str:
    return value.lower()


def normalize_source_commit_sha(value: str | None) -> str | None:
    """Normalize a SHA to lowercase if it is a valid 40-char hex value.

    Returns the stripped original value for non-strings/invalid forms so callers
    can fail closed explicitly.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        return value  # type: ignore[return-value]
    stripped = value.strip()
    if not stripped:
        return None
    if _SHA_RE.fullmatch(stripped):
        return _normalize_sha(stripped)
    return stripped


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_fixture_stores(store_path: str | Path | None, state_path: str | Path | None = None) -> dict[str, str | None]:
    """Compute deterministic integrity hashes for fixture sync stores.

    Only existing, readable files are hashed. Missing or unreadable stores yield
    ``None`` (no crash). Use :func:`verify_fixture_store_integrity` when callers
    must distinguish missing vs unreadable vs hash mismatch against the actual
    current store.
    """
    hashes: dict[str, str | None] = {}
    if store_path is not None:
        p = Path(store_path)
        if p.exists() and p.is_file():
            try:
                hashes["upcoming_csv"] = sha256_file(p)
            except OSError:
                hashes["upcoming_csv"] = None
        else:
            hashes["upcoming_csv"] = None
    if state_path is not None:
        p = Path(state_path)
        if p.exists() and p.is_file():
            try:
                hashes["sync_state_json"] = sha256_file(p)
            except OSError:
                hashes["sync_state_json"] = None
        else:
            hashes["sync_state_json"] = None
    return hashes


def verify_fixture_store_integrity(
    store_path: str | Path | None,
    expected_upcoming_hash: str | None = None,
) -> StoreIntegrity:
    """Recompute and verify actual fixture-store integrity from a supplied path.

    This is filesystem-backed integrity verification (not structural record
    validation). It reports missing, unreadable, and mismatched stores
    distinctly. A valid hash format alone does not prove a match.
    """
    if store_path is None:
        return StoreIntegrity(False, False, None, expected_upcoming_hash, "unknown", None, ["fixture_store_path_unknown"])

    p = Path(store_path)
    reasons: list[str] = []
    if not p.exists() or not p.is_file():
        reasons.append("missing_fixture_store")
        return StoreIntegrity(False, False, None, expected_upcoming_hash, "missing", None, reasons)

    try:
        actual = sha256_file(p)
    except OSError:
        reasons.append("fixture_store_unreadable")
        return StoreIntegrity(True, False, None, expected_upcoming_hash, "unreadable", None, reasons)

    matches: bool | None = None
    if expected_upcoming_hash is not None:
        if isinstance(expected_upcoming_hash, str) and _HASH64_RE.fullmatch(expected_upcoming_hash):
            matches = (actual == expected_upcoming_hash)
            if not matches:
                reasons.append("fixture_store_hash_mismatch")
        else:
            matches = None
            reasons.append("invalid_fixture_store_hash")

    return StoreIntegrity(True, True, actual, expected_upcoming_hash, "readable", matches, reasons)


def resolve_source_commit_sha(explicit: str | None = None) -> str | None:
    """Resolve source commit SHA from explicit value or environment (recorded).

    This is recorded/resolved identity only and is not verified fixture-data
    lineage. Valid uppercase hex SHAs are normalized to lowercase.
    """
    if isinstance(explicit, str) and explicit.strip():
        return normalize_source_commit_sha(explicit)
    for key in ("GITHUB_SHA", "SYNC_SOURCE_COMMIT_SHA", "SOURCE_COMMIT_SHA"):
        val = os.environ.get(key)
        if isinstance(val, str) and val.strip():
            return normalize_source_commit_sha(val)
    return None


def _normalize_sources(run: Mapping[str, Any]) -> dict[str, Any]:
    sources = run.get("sources")
    if not isinstance(sources, dict):
        return {}
    out: dict[str, Any] = {}
    for k in sorted(sources.keys(), key=lambda x: str(x)):
        v = sources.get(k)
        if isinstance(v, dict):
            out[str(k)] = dict(v)
        else:
            out[str(k)] = {"value": v}
    return out


def _provider_statuses(run: Mapping[str, Any]) -> list[str]:
    sources = run.get("sources")
    if not isinstance(sources, dict) or not sources:
        return []
    return [str((v or {}).get("status", "")).lower() if isinstance(v, dict) else "" for v in sources.values()]


def _has_degraded_provider_indicators(run: Mapping[str, Any]) -> bool:
    """Conservative degraded indicators from provider statuses and run metadata.

    - ``failed`` providers are degraded.
    - ``missing``/``skipped`` providers are treated conservatively as unavailable
      configured providers (degraded) unless existing semantics explicitly prove
      they are optional (not currently distinguishable in this codebase).
    - Legacy ``partial`` status and rejected rows are degraded.
    """
    legacy_status = str(run.get("status", "")).lower()
    statuses = _provider_statuses(run)
    any_failed = any(s == "failed" for s in statuses)
    any_unavailable = any(s in {"missing", "skipped"} for s in statuses)
    any_not_usable = any(s not in {"downloaded", "cached"} for s in statuses)
    # Conservative: unavailable/not-usable configured providers degrade coverage.
    unavailable_degraded = any_unavailable or (any_not_usable and any_failed)
    # If a provider status is unknown/not clearly usable, treat conservatively as degraded.
    unknown_unusable = any(s not in {"downloaded", "cached", "failed", "missing", "skipped", ""} for s in statuses)
    return bool(
        legacy_status == "partial"
        or any_failed
        or unavailable_degraded
        or unknown_unusable
        or run.get("rejected")
    )


def classify_sync_outcome(run: Mapping[str, Any], *, cancelled: bool = False) -> str:
    """Classify a sync run into the explicit Phase 2 outcome taxonomy.

    Precedence (corrected): CANCELLED -> FAILURE -> SUCCESS_DEGRADED ->
    NO_CHANGE -> SUCCESS_COMPLETE. Degraded conditions are never hidden by
    NO_CHANGE. This is additive and does not change legacy ``ok``/``status``.
    """
    if cancelled or run.get("cancelled") is True or str(run.get("status", "")).lower() == "cancelled":
        return OUTCOME_CANCELLED

    ok = run.get("ok") is True
    legacy_status = str(run.get("status", "")).lower()
    if not ok or legacy_status == "failed":
        return OUTCOME_FAILURE

    degraded = _has_degraded_provider_indicators(run)
    if degraded:
        return OUTCOME_SUCCESS_DEGRADED

    # Clean, verified no-mutation/no-store-diff run only.
    counts = run.get("counts") if isinstance(run.get("counts"), dict) else {}
    store_changed = bool(run.get("store_changed"))
    mutation_counts = sum(int(counts.get(k, 0) or 0) for k in ("new", "updated", "postponed", "cancelled"))
    rejected_count = len(run.get("rejected") or []) if isinstance(run.get("rejected"), list) else int(bool(run.get("rejected")))
    is_no_change = (not store_changed) and mutation_counts == 0 and rejected_count == 0
    if is_no_change:
        return OUTCOME_NO_CHANGE

    return OUTCOME_SUCCESS_COMPLETE


def _json_equal(a: Any, b: Any) -> bool:
    # Deterministic structural comparison for contract field mirrors.
    try:
        import json

        return json.dumps(a, sort_keys=True, separators=(",", ":"), default=str) == json.dumps(
            b, sort_keys=True, separators=(",", ":"), default=str
        )
    except Exception:
        return a == b


def _is_empty_provider_provenance(prov: Any) -> bool:
    if prov is None:
        return True
    if not isinstance(prov, Mapping):
        return True
    if len(prov) == 0:
        return True
    sources = prov.get("sources")
    # Structurally sufficient provenance must include provider/source evidence.
    if sources is None:
        return True
    if isinstance(sources, Mapping) and len(sources) == 0:
        return True
    return False


def validate_sync_contract(record: Mapping[str, Any], *, require_supported_version: bool = True) -> ValidationResult:
    """Structurally and semantically validate a sync contract record.

    This validates contract shape/consistency (including nested/top-level mirror
    consistency and required safety metadata). It does NOT prove that a recorded
    fixture-store hash matches the actual current fixture store; use
    :func:`verify_fixture_store_integrity` or
    :func:`evaluate_prediction_safety` with ``store_path`` for filesystem-backed
    integrity verification.
    """
    errors: list[str] = []
    if not isinstance(record, Mapping):
        return ValidationResult(False, ["record_not_mapping"])

    has_nested = isinstance(record.get("sync_contract"), Mapping)
    nested: Mapping[str, Any] = record["sync_contract"] if has_nested else {}
    c: Mapping[str, Any] = nested if has_nested else record

    # F-01: reject contradictory nested/top-level mirrored fields.
    if has_nested:
        for field in _CONTRACT_FIELDS:
            if field in nested and field in record and not _json_equal(nested.get(field), record.get(field)):
                errors.append(f"contradictory_{field}")
        # reason_codes is an alias/mirror of prediction-safety reasons when emitted.
        if "reason_codes" in nested and "reason_codes" in record and not _json_equal(nested.get("reason_codes"), record.get("reason_codes")):
            errors.append("contradictory_reason_codes")
        if "prediction_safe_reasons" in nested and "reason_codes" in nested and not _json_equal(nested.get("prediction_safe_reasons"), nested.get("reason_codes")):
            errors.append("contradictory_reason_codes")
        if "prediction_safe_reasons" in record and "reason_codes" in record and not _json_equal(record.get("prediction_safe_reasons"), record.get("reason_codes")):
            errors.append("contradictory_reason_codes")

    version = c.get("contract_version", record.get("contract_version"))
    if require_supported_version:
        if version not in SUPPORTED_CONTRACT_VERSIONS:
            errors.append("unsupported_contract_version")
    elif version is not None and version not in SUPPORTED_CONTRACT_VERSIONS:
        errors.append("unsupported_contract_version")

    outcome = c.get("sync_outcome", record.get("sync_outcome"))
    if outcome not in SYNC_OUTCOMES:
        errors.append("invalid_sync_outcome")

    sync_completed = c.get("sync_completed", record.get("sync_completed"))
    if not isinstance(sync_completed, bool):
        errors.append("invalid_sync_completed")

    if "prediction_safe" not in c and "prediction_safe" not in record:
        errors.append("missing_prediction_safe")
        ps_val = None
    else:
        ps_val = c.get("prediction_safe", record.get("prediction_safe"))
        if not isinstance(ps_val, bool):
            errors.append("invalid_prediction_safe")

    sha = c.get("source_commit_sha", record.get("source_commit_sha"))
    if sha is not None and not _is_hex_sha(sha):
        errors.append("invalid_source_commit_sha")

    hashes = c.get("fixture_store_hashes", record.get("fixture_store_hashes"))
    if hashes is None or not isinstance(hashes, Mapping):
        errors.append("missing_or_invalid_fixture_store_hashes")
        hashes = None
    else:
        for _, v in hashes.items():
            if v is None:
                continue
            if not (isinstance(v, str) and _HASH64_RE.fullmatch(v)):
                errors.append("invalid_fixture_store_hash_value")
                break

    prov = c.get("provider_provenance", record.get("provider_provenance"))
    if prov is None or not isinstance(prov, Mapping):
        errors.append("missing_or_invalid_provider_provenance")
        prov = None

    reasons = c.get("prediction_safe_reasons", record.get("prediction_safe_reasons"))
    if reasons is None or not isinstance(reasons, list) or not all(isinstance(x, str) for x in reasons):
        errors.append("missing_or_invalid_prediction_safe_reasons")
        reasons = None

    reason_codes = c.get("reason_codes", record.get("reason_codes"))
    if reason_codes is not None:
        if not isinstance(reason_codes, list) or not all(isinstance(x, str) for x in reason_codes):
            errors.append("missing_or_invalid_prediction_safe_reasons")
        elif isinstance(reasons, list) and not _json_equal(reason_codes, reasons):
            errors.append("contradictory_reason_codes")

    # F-09: timestamps/completion fields for safe interpretation.
    evaluated_at = c.get("evaluated_at", record.get("evaluated_at"))
    if evaluated_at is not None and not isinstance(evaluated_at, str):
        errors.append("invalid_evaluated_at")

    # Consistency: unsafe outcomes/incomplete or missing evidence cannot claim safety.
    if isinstance(ps_val, bool) and ps_val is True:
        if outcome in {OUTCOME_FAILURE, OUTCOME_CANCELLED}:
            errors.append("unsafe_outcome_marked_prediction_safe")
        if not isinstance(sync_completed, bool) or sync_completed is not True:
            errors.append("incomplete_sync_marked_prediction_safe")
        if sha is None:
            errors.append("missing_source_commit_sha_marked_prediction_safe")
        elif not _is_hex_sha(sha):
            errors.append("invalid_source_commit_sha_marked_prediction_safe")
        if isinstance(hashes, Mapping):
            up = hashes.get("upcoming_csv")
            if up is None or not (isinstance(up, str) and _HASH64_RE.fullmatch(up)):
                errors.append("missing_or_invalid_fixture_hash_marked_prediction_safe")
        else:
            errors.append("missing_fixture_hashes_marked_prediction_safe")
        if _is_empty_provider_provenance(prov):
            errors.append("provider_provenance_incomplete_marked_prediction_safe")

    return ValidationResult(len(errors) == 0, _dedupe_reasons(errors))


def assert_valid_sync_contract(record: Mapping[str, Any], **kwargs: Any) -> None:
    result = validate_sync_contract(record, **kwargs)
    if not result.ok:
        raise ContractValidationError(";".join(result.errors))


def _get_previous_contract_record(previous_state: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if not isinstance(previous_state, dict):
        return None
    lr = previous_state.get("last_run")
    if not isinstance(lr, dict):
        return None
    # Return the full last_run record for strict validation (supports nested and flat forms).
    if isinstance(lr.get("sync_contract"), dict):
        return lr
    if "sync_outcome" in lr and "prediction_safe" in lr and "contract_version" in lr:
        return lr
    return None


def _extract_contract_view(record: Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(record.get("sync_contract"), Mapping):
        nested = record["sync_contract"]
        # Prefer nested, but callers should only use after consistency validation.
        return nested
    return record


def _is_prior_contract_strictly_safe_for_no_change(prev_record: Mapping[str, Any], actual_store: StoreIntegrity) -> tuple[bool, list[str], str | None, dict[str, Any] | None]:
    reasons: list[str] = []

    v = validate_sync_contract(prev_record, require_supported_version=True)
    if not v.ok:
        reasons.extend([f"no_change_prior_invalid:{e}" for e in v.errors])
        reasons.append("no_change_prior_contract_invalid")
        return False, _dedupe_reasons(reasons), None, None

    prev = _extract_contract_view(prev_record)
    prev_outcome = prev.get("sync_outcome", prev_record.get("sync_outcome"))
    if prev_outcome not in SYNC_OUTCOMES:
        reasons.append("no_change_prior_outcome_invalid")
    if prev_outcome in {OUTCOME_FAILURE, OUTCOME_CANCELLED}:
        reasons.append("no_change_prior_outcome_unsafe")

    prev_prediction_safe = prev.get("prediction_safe", prev_record.get("prediction_safe"))
    if prev_prediction_safe is not True:
        reasons.append("no_change_prior_not_prediction_safe")

    prev_completed = prev.get("sync_completed", prev_record.get("sync_completed"))
    if prev_completed is not True:
        reasons.append("no_change_prior_sync_incomplete")

    prev_sha_raw = prev.get("source_commit_sha", prev_record.get("source_commit_sha"))
    prev_sha = normalize_source_commit_sha(prev_sha_raw) if isinstance(prev_sha_raw, str) else prev_sha_raw
    if not _is_hex_sha(prev_sha):
        reasons.append("no_change_prior_source_commit_unknown")
        prev_sha = None

    prev_hashes = prev.get("fixture_store_hashes", prev_record.get("fixture_store_hashes"))
    if not isinstance(prev_hashes, Mapping):
        reasons.append("no_change_prior_fixture_hashes_missing")
        prev_hashes = None
    else:
        up = prev_hashes.get("upcoming_csv")
        if not (isinstance(up, str) and _HASH64_RE.fullmatch(up)):
            reasons.append("no_change_prior_fixture_hashes_missing")

    prev_prov = prev.get("provider_provenance", prev_record.get("provider_provenance"))
    if _is_empty_provider_provenance(prev_prov):
        reasons.append("no_change_prior_provenance_incomplete")

    # Prior hash must match actual current fixture-store hash (recomputed).
    if actual_store.state == "missing":
        reasons.append("missing_fixture_store")
    elif actual_store.state == "unreadable":
        reasons.append("fixture_store_unreadable")
    elif actual_store.state == "unknown":
        reasons.extend(actual_store.reasons)
    elif actual_store.state == "readable":
        prev_up = prev_hashes.get("upcoming_csv") if isinstance(prev_hashes, Mapping) else None
        if isinstance(prev_up, str) and _HASH64_RE.fullmatch(prev_up) and actual_store.actual_hash:
            if prev_up != actual_store.actual_hash:
                reasons.append("no_change_fixture_hash_mismatch")
        else:
            reasons.append("no_change_prior_fixture_hashes_missing")

    ok = len(reasons) == 0
    return ok, _dedupe_reasons(reasons), prev_sha if isinstance(prev_sha, str) else None, dict(prev_hashes) if isinstance(prev_hashes, Mapping) else None


def evaluate_prediction_safety(
    outcome: str,
    *,
    source_commit_sha: str | None,
    fixture_store_hashes: Mapping[str, Any] | None,
    provider_provenance: Mapping[str, Any] | None,
    sync_completed: bool,
    store_path: str | Path | None = None,
    previous_state: Mapping[str, Any] | None = None,
    cancelled: bool = False,
    degraded_scope_sufficient: bool | None = None,
    record_valid: bool = True,
) -> tuple[bool, list[str]]:
    """Compute explicit prediction safety decision (never defaults to true).

    ``source_commit_sha`` is treated as recorded/resolved identity only (not
    verified data lineage). ``degraded_scope_sufficient=True`` is a caller
    attestation for degraded-scope sufficiency and does not bypass required
    integrity/provenance/completion checks.
    """
    reasons: list[str] = []

    if not record_valid:
        reasons.append("contract_record_invalid")
    if outcome not in SYNC_OUTCOMES:
        reasons.append("sync_outcome_invalid")
    if outcome in {OUTCOME_FAILURE, OUTCOME_CANCELLED} or cancelled:
        if outcome == OUTCOME_FAILURE:
            reasons.append("sync_failed")
        if outcome == OUTCOME_CANCELLED or cancelled:
            reasons.append("sync_cancelled")
        return False, _dedupe_reasons(reasons)

    # Common required checks for outcomes that could be safe.
    if not sync_completed:
        reasons.append("sync_not_completed")

    normalized_sha = normalize_source_commit_sha(source_commit_sha) if isinstance(source_commit_sha, str) else source_commit_sha
    if normalized_sha is None:
        reasons.append("missing_source_commit_sha")
    elif not _is_hex_sha(normalized_sha):
        reasons.append("invalid_source_commit_sha")

    hashes = dict(fixture_store_hashes or {})
    upcoming_hash = hashes.get("upcoming_csv")
    if not hashes:
        reasons.append("missing_fixture_store_hashes")
    if upcoming_hash is None:
        reasons.append("missing_fixture_store_hash")
    elif not (isinstance(upcoming_hash, str) and _HASH64_RE.fullmatch(upcoming_hash)):
        reasons.append("invalid_fixture_store_hash")

    store_integrity = verify_fixture_store_integrity(
        store_path,
        expected_upcoming_hash=upcoming_hash if isinstance(upcoming_hash, str) else None,
    )
    reasons.extend(store_integrity.reasons)

    if _is_empty_provider_provenance(provider_provenance):
        # Distinguish missing vs present-but-empty/malformed.
        if provider_provenance is None:
            reasons.append("missing_provider_provenance")
        else:
            reasons.append("provider_provenance_incomplete")

    if outcome == OUTCOME_SUCCESS_COMPLETE:
        return (len(reasons) == 0), _dedupe_reasons(reasons)

    if outcome == OUTCOME_SUCCESS_DEGRADED:
        reasons.append("sync_degraded")
        if degraded_scope_sufficient is True:
            # explicit caller attestation only; cannot bypass required checks
            pass
        elif degraded_scope_sufficient is False:
            reasons.append("degraded_scope_explicitly_rejected")
        else:
            reasons.append("degraded_scope_not_explicitly_approved")

        blocking = [r for r in reasons if r != "sync_degraded"]
        safe = degraded_scope_sufficient is True and len(blocking) == 0
        return safe, _dedupe_reasons(reasons)

    if outcome == OUTCOME_NO_CHANGE:
        reasons.append("no_change_requires_verification")
        prev_record = _get_previous_contract_record(previous_state)
        if prev_record is None:
            reasons.append("no_change_prior_contract_missing")
            safe = False
            return safe, _dedupe_reasons(reasons)

        prev_ok, prev_reasons, _, _ = _is_prior_contract_strictly_safe_for_no_change(prev_record, store_integrity)
        reasons.extend(prev_reasons)

        blocking = [r for r in reasons if r != "no_change_requires_verification"]
        safe = prev_ok and len(blocking) == 0
        return safe, _dedupe_reasons(reasons)

    reasons.append("unhandled_outcome")
    return False, _dedupe_reasons(reasons)


def build_sync_contract(
    run: Mapping[str, Any],
    *,
    store_path: str | Path | None,
    state_path: str | Path | None = None,
    previous_state: Mapping[str, Any] | None = None,
    source_commit_sha: str | None = None,
    cancelled: bool = False,
    degraded_scope_sufficient: bool | None = None,
) -> dict[str, Any]:
    """Build additive contract fields for a sync run result.

    Does not mutate legacy field meanings. Returns a new dict merged over
    ``run``. For ``SUCCESS_DEGRADED`` outcomes, prediction safety requires an
    explicit caller-supplied ``degraded_scope_sufficient=True`` attestation and
    still cannot bypass required integrity/provenance/completion checks.
    """
    base = dict(run)
    resolved_sha = resolve_source_commit_sha(source_commit_sha)
    hashes = hash_fixture_stores(store_path, state_path)
    provenance = _normalize_sources(base)
    provider_provenance = {
        "sources": provenance,
        "started_at": base.get("started_at"),
        "finished_at": base.get("finished_at"),
        "store_changed": base.get("store_changed"),
        "counts": base.get("counts") if isinstance(base.get("counts"), dict) else {},
        "historical_skipped": base.get("historical_skipped"),
        "rejected_count": len(base.get("rejected") or []) if isinstance(base.get("rejected"), list) else base.get("rejected"),
    }

    outcome = classify_sync_outcome(base, cancelled=cancelled)
    sync_completed = True  # builder called for a completed run record

    # Record explicit degraded-scope assessment (never heuristic auto-approval).
    degraded_scope_explicitly_assessed = degraded_scope_sufficient is not None
    if outcome != OUTCOME_SUCCESS_DEGRADED:
        degraded_scope_sufficient = None
        degraded_scope_explicitly_assessed = False

    prediction_safe, reasons = evaluate_prediction_safety(
        outcome,
        source_commit_sha=resolved_sha,
        fixture_store_hashes=hashes,
        provider_provenance=provider_provenance,
        sync_completed=sync_completed,
        store_path=store_path,
        previous_state=previous_state,
        cancelled=cancelled,
        degraded_scope_sufficient=degraded_scope_sufficient,
        record_valid=True,
    )

    # Canonical reason list; reason_codes is a compatibility mirror.
    canonical_reasons = list(reasons)
    contract = {
        "contract_version": CONTRACT_VERSION,
        "sync_outcome": outcome,
        "sync_completed": sync_completed,
        "source_commit_sha": resolved_sha,
        "fixture_store_hashes": hashes,
        "provider_provenance": provider_provenance,
        "prediction_safe": bool(prediction_safe),
        "prediction_safe_reasons": canonical_reasons,
        "reason_codes": list(canonical_reasons),
        "evaluated_at": base.get("finished_at") or base.get("started_at"),
        "degraded_scope_sufficient": degraded_scope_sufficient if outcome == OUTCOME_SUCCESS_DEGRADED else None,
        "degraded_scope_explicitly_assessed": degraded_scope_explicitly_assessed if outcome == OUTCOME_SUCCESS_DEGRADED else False,
    }

    enriched = dict(base)
    enriched.update(contract)
    enriched["sync_contract"] = dict(contract)
    return enriched

