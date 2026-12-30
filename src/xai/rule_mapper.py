"""Deterministic normalization for suitability and price-band XAI signals."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable, Literal

ReasonSeverity = Literal["ok", "caution", "blocked", "missing_data"]


@dataclass(frozen=True)
class NormalizedReason:
    code: str
    label: str
    severity: ReasonSeverity
    is_missing_flag: bool


@dataclass(frozen=True)
class NormalizedSuitability:
    status: str
    rule_score: float
    ok_items: tuple[NormalizedReason, ...]
    caution_items: tuple[NormalizedReason, ...]
    blocked_items: tuple[NormalizedReason, ...]
    missing_data_items: tuple[NormalizedReason, ...]


REASON_MAP: dict[str, tuple[str, ReasonSeverity, bool]] = {
    "SEASON_OK": ("Requested season is supported", "ok", False),
    "SEASON_MISMATCH": ("Requested season is not supported", "blocked", False),
    "ROTATION_RULE_MISSING": ("Rotation rule is missing", "missing_data", True),
    "CROP_SEASON_NOT_ALLOWED": ("Crop is not allowed in this season", "blocked", False),
    "ROTATION_NO_PREV": ("No previous crop was provided", "caution", False),
    "ROTATION_MONOCULTURE_CAUTION": (
        "Monoculture/repeated-crop caution because the same crop was used consecutively",
        "caution",
        False,
    ),
    "ROTATION_OK": ("Rotation is acceptable", "ok", False),
    "SOIL_DISTRICT_MISSING": ("Soil data for the district is missing", "missing_data", True),
    "SOIL_DEFICIENCY_FLAG": (
        "Soil deficiency status is unverified",
        "missing_data",
        True,
    ),
    "SOIL_OK": ("Soil checks passed", "ok", False),
}


def map_reason_code(code: str) -> NormalizedReason:
    """Map one emitted reason code, explicitly handling unknown codes."""

    normalized_code = str(code).strip()
    if not normalized_code:
        normalized_code = "UNKNOWN_REASON_CODE"

    mapping = REASON_MAP.get(normalized_code)
    if mapping is None:
        return NormalizedReason(
            code="UNKNOWN_REASON_CODE",
            label=f"Unknown reason code: {normalized_code}",
            severity="missing_data",
            is_missing_flag=True,
        )

    label, severity, is_missing = mapping
    return NormalizedReason(
        code=normalized_code,
        label=label,
        severity=severity,
        is_missing_flag=is_missing,
    )


def normalize_suitability(
    status: str,
    rule_score: float,
    reason_codes: Iterable[str],
) -> NormalizedSuitability:
    """Normalize suitability fields and partition mapped reasons by severity."""

    normalized_status = str(status).strip().lower()
    if normalized_status not in {"eligible", "caution", "ineligible"}:
        raise ValueError(f"Unsupported suitability status: {status!r}")

    try:
        score = float(rule_score)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rule_score must be a finite number: {rule_score!r}") from exc
    if not isfinite(score):
        raise ValueError(f"rule_score must be a finite number: {rule_score!r}")

    mapped = tuple(map_reason_code(code) for code in reason_codes)
    partitions: dict[ReasonSeverity, list[NormalizedReason]] = {
        "ok": [],
        "caution": [],
        "blocked": [],
        "missing_data": [],
    }
    for item in mapped:
        partitions[item.severity].append(item)

    return NormalizedSuitability(
        status=normalized_status,
        rule_score=score,
        ok_items=tuple(partitions["ok"]),
        caution_items=tuple(partitions["caution"]),
        blocked_items=tuple(partitions["blocked"]),
        missing_data_items=tuple(partitions["missing_data"]),
    )


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def normalize_price_band(
    price_low: Any = None,
    price_mid: Any = None,
    price_high: Any = None,
    price_source_status: str | None = None,
) -> dict[str, Any]:
    """Normalize optional price bands without substituting missing values."""

    del price_source_status
    low = _finite_number(price_low)
    mid = _finite_number(price_mid)
    high = _finite_number(price_high)
    raw_values = (price_low, price_mid, price_high)
    values = (low, mid, high)

    if any(value is None for value in raw_values):
        return {
            "price_source_status": "unavailable",
            "price_low": None,
            "price_mid": None,
            "price_high": None,
            "formatted_range": None,
            "formatted_midpoint": None,
            "band_width": None,
            "band_width_pct": None,
            "flags": ["PRICE_BAND_UNAVAILABLE"],
        }

    if any(value is None for value in values):
        return {
            "price_source_status": "unavailable",
            "price_low": None,
            "price_mid": None,
            "price_high": None,
            "formatted_range": None,
            "formatted_midpoint": None,
            "band_width": None,
            "band_width_pct": None,
            "flags": ["PRICE_BAND_INVALID"],
        }

    assert low is not None and mid is not None and high is not None
    if not (low <= mid <= high) or mid <= 0:
        return {
            "price_source_status": "unavailable",
            "price_low": None,
            "price_mid": None,
            "price_high": None,
            "formatted_range": None,
            "formatted_midpoint": None,
            "band_width": None,
            "band_width_pct": None,
            "flags": ["PRICE_BAND_INVALID"],
        }

    width = high - low
    return {
        "price_source_status": "forecast",
        "price_low": low,
        "price_mid": mid,
        "price_high": high,
        "formatted_range": f"₹{low:,.0f}–₹{high:,.0f}/qtl",
        "formatted_midpoint": f"₹{mid:,.0f}/qtl",
        "band_width": width,
        "band_width_pct": width / mid * 100,
        "flags": [],
    }


def normalize_leg_signals(
    rule_status: str,
    rule_score: float,
    reason_codes: Iterable[str],
    price_band: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine suitability and optional price signals for downstream rendering."""

    suitability = normalize_suitability(rule_status, rule_score, reason_codes)
    normalized_price = price_band or normalize_price_band()
    return {
        "rule_status": suitability.status,
        "rule_score": suitability.rule_score,
        "ok_items": suitability.ok_items,
        "caution_items": suitability.caution_items,
        "blocked_items": suitability.blocked_items,
        "missing_data_items": suitability.missing_data_items,
        "price_band": normalized_price,
    }
