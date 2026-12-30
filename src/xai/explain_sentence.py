"""Deterministic plain-language explanations for normalized XAI signals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _normalized_signals(
    leg_record: Mapping[str, Any],
    normalized_signals: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    if normalized_signals is not None:
        return normalized_signals

    reason_codes = leg_record.get("reason_codes") or []
    price_band = leg_record.get("price_band")
    if price_band is None:
        from src.xai.rule_mapper import normalize_price_band

        price_band = normalize_price_band(
            leg_record.get("price_low"),
            leg_record.get("price_mid"),
            leg_record.get("price_high"),
            leg_record.get("price_source_status"),
        )

    from src.xai.rule_mapper import normalize_leg_signals

    return normalize_leg_signals(
        leg_record.get("status", "ineligible"),
        leg_record.get("rule_score", 0.0),
        reason_codes,
        price_band,
    )


def _driver_text(shap_row: Mapping[str, Any] | None) -> str:
    if not shap_row or shap_row.get("status") == "unavailable":
        return ""

    drivers: list[str] = []
    for item in (shap_row.get("top_positive") or [])[:1]:
        feature = _text(item.get("feature"))
        value = item.get("shap_value")
        if feature and isinstance(value, (int, float)):
            drivers.append(f"{feature} adds {value:+.2f} model-yield delta")

    for item in (shap_row.get("top_negative") or [])[:1]:
        feature = _text(item.get("feature"))
        value = item.get("shap_value")
        if feature and isinstance(value, (int, float)):
            drivers.append(f"{feature} subtracts {abs(value):.2f} model-yield delta")
    return "; ".join(drivers)


def _gap_text(
    leg_record: Mapping[str, Any],
    normalized_signals: Mapping[str, Any],
) -> list[str]:
    gaps: list[str] = []
    reasons = list(normalized_signals.get("missing_data_items") or [])
    reason_codes = {_text(item.code) for item in reasons}
    blocked_codes = {
        _text(item.code)
        for item in normalized_signals.get("blocked_items") or []
    }

    if "SOIL_DISTRICT_MISSING" in reason_codes:
        gaps.append("soil data for the district")
    if "SOIL_DEFICIENCY_FLAG" in reason_codes:
        gaps.append("verified soil deficiency information")
    if "ROTATION_RULE_MISSING" in reason_codes:
        gaps.append("rotation rule")
    if "SEASON_MISMATCH" in blocked_codes:
        gaps.append("calendar confirmation")
    if leg_record.get("prev_crop") is None and not leg_record.get(
        "is_first_season", False
    ):
        gaps.append("previous-crop history")

    price_band = normalized_signals.get("price_band") or {}
    if price_band.get("price_source_status") != "forecast":
        gaps.append("price forecast band")

    return gaps


def generate_leg_explanation(
    leg_record: Mapping[str, Any],
    shap_row: Mapping[str, Any] | None = None,
    normalized_signals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one auditable sentence and separate data-gap/flag structures."""

    signals = _normalized_signals(leg_record, normalized_signals)
    status = _text(signals.get("rule_status") or leg_record.get("status"))
    district = _text(leg_record.get("district"))
    season = _text(leg_record.get("season"))
    crop = _text(leg_record.get("crop"))
    prev_crop = leg_record.get("prev_crop")

    crop_text = f" for {crop}" if crop else ""
    season_text = f" in {season}" if season else ""
    location = f" in {district}" if district else ""
    if prev_crop is None:
        constraint = "as a first-season leg"
    else:
        constraint = f"after {_text(prev_crop)}"

    lead = f"{status.capitalize()}{crop_text}{season_text}{location} ({constraint})"

    reason_items = [
        *_items(signals, "caution_items"),
        *_items(signals, "blocked_items"),
    ]
    if reason_items:
        lead += f", with {reason_items[0].label.lower()}"

    parts = [lead]
    driver_text = _driver_text(shap_row)
    if driver_text:
        parts.append(f"yield drivers: {driver_text}")

    price_band = signals.get("price_band") or {}
    if price_band.get("price_source_status") == "forecast":
        range_text = price_band.get("formatted_range")
        midpoint_text = price_band.get("formatted_midpoint")
        price_text = f"price forecast {range_text}"
        if midpoint_text:
            price_text += f" (midpoint {midpoint_text})"
        parts.append(price_text)
    else:
        parts.append("price forecast band unavailable")

    parts.append("model-based simulated decision support, not guaranteed farm income")
    sentence = "; ".join(parts).rstrip("; ") + "."

    gaps = _gap_text(leg_record, signals)
    data_gaps_clause = f"Data gaps: {', '.join(gaps)}." if gaps else ""

    flags: list[str] = []
    for key in ("blocked_items", "caution_items", "missing_data_items"):
        flags.extend(item.code for item in _items(signals, key))
    price_flags = (signals.get("price_band") or {}).get("flags") or []
    flags.extend(str(flag) for flag in price_flags)

    return {
        "sentence": sentence,
        "data_gaps_clause": data_gaps_clause,
        "flags": list(dict.fromkeys(flags)),
        "status": status,
        "rule_score": signals.get("rule_score"),
        "shap_row": shap_row,
    }


def _items(signals: Mapping[str, Any], key: str) -> list[Any]:
    value = signals.get(key)
    return list(value or [])


def generate_plan_summary(
    plan_legs: Iterable[Mapping[str, Any]],
    plan_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic plan-level summary from provided leg records."""

    legs = list(plan_legs)
    explanations = [
        leg if "sentence" in leg else generate_leg_explanation(leg)
        for leg in legs
    ]

    meta = plan_meta or {}
    districts = sorted({_text(leg.get("district")) for leg in legs if leg.get("district")})
    seasons = [_text(leg.get("season")) for leg in legs if leg.get("season")]
    statuses = [_text(leg.get("status")) for leg in legs if leg.get("status")]
    eligible_count = sum(status == "eligible" for status in statuses)
    caution_count = sum(status == "caution" for status in statuses)
    ineligible_count = sum(status == "ineligible" for status in statuses)

    headline = f"{', '.join(districts) or 'Plan'}: {' -> '.join(seasons)}"
    headline += (
        f"; {eligible_count} eligible, {caution_count} caution, "
        f"{ineligible_count} ineligible"
    )

    profit = meta.get("expected_profit")
    if profit is not None:
        try:
            headline += f"; expected profit ₹{float(profit):,.0f}"
        except (TypeError, ValueError):
            headline += "; expected profit provided but not numeric"

    all_flags = [
        flag
        for explanation in explanations
        for flag in (explanation.get("flags") or [])
    ]
    leg_reason_codes = [
        str(code)
        for leg in legs
        for code in (leg.get("reason_codes") or [])
    ]
    trade_offs = [
        flag
        for flag in all_flags
        if flag not
        in {
            "SEASON_OK",
            "ROTATION_OK",
            "SOIL_OK",
            "PRICE_BAND_UNAVAILABLE",
        }
    ]
    strengths = [
        code
        for code in leg_reason_codes
        if code in {"SEASON_OK", "ROTATION_OK", "SOIL_OK"}
    ]

    data_gaps = [
        gap
        for explanation in explanations
        for gap in _split_gaps(explanation.get("data_gaps_clause"))
    ]
    gap_line = (
        f"Data gaps: {', '.join(dict.fromkeys(data_gaps))}; "
        "simulated model output is not guaranteed farm income."
        if data_gaps
        else "Data gaps: none reported; simulated model output is not guaranteed farm income."
    )

    return {
        "headline": headline,
        "key_strengths": list(dict.fromkeys(strengths)),
        "primary_trade_offs": list(dict.fromkeys(trade_offs)),
        "data_gaps_clause": gap_line,
        "leg_explanations": explanations,
    }


def render_optimizer_plan_file(
    plan_path: str | Path,
    plan_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render every row from a Step 6 CSV/JSON plan without dropping records."""

    path = Path(plan_path)
    if path.suffix.lower() == ".csv":
        rows = pd.read_csv(path).to_dict(orient="records")
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("plan_legs")
        if not isinstance(rows, list):
            raise ValueError("JSON plan must be a list or contain a plan_legs list")
    else:
        raise ValueError("Step 6 plan path must be CSV or JSON")

    required = {"district", "season", "crop", "status", "rule_score"}
    missing_rows = [
        index
        for index, row in enumerate(rows)
        if required.difference(row)
    ]
    if missing_rows:
        raise ValueError(
            f"Step 6 plan rows missing required fields: {missing_rows}"
        )

    rendered = [
        generate_leg_explanation(
            row,
            normalized_signals=row.get("normalized_signals"),
        )
        for row in rows
    ]
    summary = generate_plan_summary(
        [
            {**row, "sentence": rendered[index]["sentence"]}
            for index, row in enumerate(rows)
        ],
        plan_meta,
    )
    summary["leg_explanations"] = rendered
    summary["row_count"] = len(rows)
    return summary


def _split_gaps(clause: Any) -> list[str]:
    if not clause:
        return []
    return [
        gap.strip().rstrip(".")
        for gap in str(clause).removeprefix("Data gaps: ").split(",")
    ]
