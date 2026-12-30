from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any


_MISSING = object()
_SHAP_SLOTS = ("soil_npk_ph", "weather", "price_forecast", "rotation_rule")
_DEFAULT_SEASONS = ("Kharif", "Rabi")


def _value(item: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(item, Mapping):
            candidate = item.get(name, _MISSING)
        else:
            candidate = getattr(item, name, _MISSING)
        if candidate is not _MISSING:
            return candidate
    return default


def _number(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.replace("→", "->").split("->") if part.strip()]
    if isinstance(value, Iterable) and not isinstance(value, (bytes, Mapping)):
        return list(value)
    return [value]


def _forecast(plan: Any) -> dict[str, Any]:
    raw = _value(plan, "price_forecast", default={})
    point = _value(raw, "point", "forecast", default=None)
    low = _value(raw, "low", "lower_80", default=None)
    high = _value(raw, "high", "upper_80", default=None)
    if point is None:
        point = _value(plan, "price_point", "forecast", default=None)
    if low is None:
        low = _value(plan, "price_low", "lower_80", default=None)
    if high is None:
        high = _value(plan, "price_high", "upper_80", default=None)
    return {
        "point": _number(point),
        "low": _number(low),
        "high": _number(high),
        "unit": "INR/quintal",
    }


def _cost_source_text(source: Any) -> str:
    if source is None:
        return ""
    if isinstance(source, Mapping):
        return " ".join(str(value) for value in source.values()).lower()
    return str(source).lower()


def _cost_flag(plan: Any, source: Any, flag_names: tuple[str, ...], markers: tuple[str, ...]) -> bool:
    explicit = _value(plan, *flag_names, default=False)
    source_text = _cost_source_text(source)
    return bool(explicit) or any(marker in source_text for marker in markers)


def _seasons(plans: list[Any], horizon_seasons: int | Iterable[Any]) -> tuple[list[Any], int]:
    if isinstance(horizon_seasons, bool):
        raise TypeError("horizon_seasons must be a non-negative integer or a season sequence")
    if isinstance(horizon_seasons, int):
        if horizon_seasons < 0:
            raise ValueError("horizon_seasons must be non-negative")
        count = horizon_seasons
        supplied_seasons: list[Any] = []
    else:
        supplied_seasons = _as_list(horizon_seasons)
        count = len(supplied_seasons)

    if supplied_seasons:
        return supplied_seasons, count

    for plan in plans:
        plan_seasons = _value(plan, "seasons", default=None)
        if plan_seasons is not None:
            parsed = _as_list(plan_seasons)
            if parsed:
                return parsed, count
    return [_DEFAULT_SEASONS[index % len(_DEFAULT_SEASONS)] for index in range(count)], count


def _format_plan(plan: Any) -> dict[str, Any]:
    source = _value(plan, "cost_source", default=None)
    cost = _value(plan, "cost_of_cultivation", "cultivation_cost", "cost", default=None)
    raw_rules = _value(plan, "applied_rules", "rules", "rule_trace", default=[])
    return {
        "sequence": _as_list(_value(plan, "sequence", "crop_sequence", default=[])),
        "suitability_score": _number(
            _value(plan, "suitability_score", "rule_score", default=None)
        ),
        "price_forecast": _forecast(plan),
        "gross_revenue": _number(_value(plan, "gross_revenue", "revenue", default=None)),
        "cost_of_cultivation": _number(cost),
        "soil_bonus_value": _number(
            _value(plan, "soil_bonus_value", "soil_bonus", default=None)
        ),
        "net_profit": _number(_value(plan, "net_profit", "profit", default=None)),
        "applied_rules": _as_list(raw_rules),
        "cost_source": source,
        "_cost_missing": cost is None,
        "_cost_estimated": _cost_flag(
            plan,
            source,
            ("estimated_cost", "cost_estimated", "cost_is_estimated"),
            ("estimated", "estimate", "proxy"),
        ),
        "_cost_uncovered": _cost_flag(
            plan,
            source,
            ("uncovered_no_public_download", "cost_uncovered_no_public_download"),
            ("uncovered_no_public_download",),
        ),
    }


def build_advisory_response(
    plans: Iterable[Any],
    district: str,
    horizon_seasons: int | Iterable[Any],
    rejected_summary: Any = None,
    model_mode: str = "dummy",
    include_shap_placeholders: bool = True,
) -> dict[str, Any]:
    """Convert optimizer plan objects into a ranked, frontend-ready advisory payload."""
    if isinstance(plans, (str, bytes, Mapping)) or not isinstance(plans, Iterable):
        raise TypeError("plans must be an iterable of plan objects")

    plan_list = list(plans)
    seasons, horizon_count = _seasons(plan_list, horizon_seasons)
    formatted = [_format_plan(plan) for plan in plan_list]
    formatted = [
        plan
        for _, plan in sorted(
            enumerate(formatted),
            key=lambda entry: (
                entry[1]["net_profit"] is None,
                -(entry[1]["net_profit"] or 0.0),
                entry[0],
            ),
        )
    ]

    missing_cost = any(plan["_cost_missing"] for plan in formatted)
    estimated_cost = any(plan["_cost_estimated"] for plan in formatted)
    uncovered_cost = any(plan["_cost_uncovered"] for plan in formatted)
    dummy_model = str(model_mode).strip().lower() == "dummy"
    warnings: list[str] = []
    if missing_cost:
        warnings.append("Cost of cultivation is missing for one or more plans.")
    if estimated_cost:
        warnings.append("Cost of cultivation is estimated for one or more plans.")
    if uncovered_cost:
        warnings.append("Cost data is uncovered: uncovered_no_public_download.")
    if dummy_model:
        warnings.append("Dummy model output is illustrative and should not be treated as a validated forecast.")

    ranked_plans: list[dict[str, Any]] = []
    rule_trace: list[str] = []
    for rank, plan in enumerate(formatted, start=1):
        ranked_plans.append(
            {
                "rank": rank,
                "sequence": plan["sequence"],
                "suitability_score": plan["suitability_score"],
                "price_forecast": plan["price_forecast"],
                "gross_revenue": plan["gross_revenue"],
                "cost_of_cultivation": plan["cost_of_cultivation"],
                "soil_bonus_value": plan["soil_bonus_value"],
                "net_profit": plan["net_profit"],
                "applied_rules": plan["applied_rules"],
                "cost_source": plan["cost_source"],
            }
        )
        sequence = " -> ".join(str(crop) for crop in plan["sequence"]) or "unspecified crop sequence"
        rule_text = ", ".join(str(rule) for rule in plan["applied_rules"])
        if rule_text:
            rule_trace.append(f"Plan {rank} ({sequence}) applied: {rule_text}.")
        else:
            rule_trace.append(f"Plan {rank} ({sequence}) has no applied-rule details supplied.")

    return {
        "metadata": {
            "district": district,
            "seasons": seasons,
            "horizon_seasons": horizon_count,
            "model_mode": model_mode,
            "data_quality": {
                "missing_cost": missing_cost,
                "estimated_cost": estimated_cost,
                "uncovered_no_public_download": uncovered_cost,
                "dummy_model_warning": dummy_model,
                "warnings": warnings,
            },
            "rejected_summary": rejected_summary,
        },
        "ranked_plans": ranked_plans,
        "explanations": {
            "rule_trace": rule_trace,
            "shap_contributions": {
                slot: [] if include_shap_placeholders else None for slot in _SHAP_SLOTS
            },
        },
    }
