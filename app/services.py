"""Cached loaders and safe backend wrappers for the Streamlit application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import json
import pandas as pd
import streamlit as st

from src.forecasting import forecast_price as _forecast_price
from src.suitability import evaluate_candidates
from src.xai import (
    explain_yield_rows,
    generate_leg_explanation,
    generate_plan_summary,
    normalize_leg_signals,
    normalize_price_band,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ServiceStatus:
    status: str
    error: str | None = None
    flags: tuple[str, ...] = ()


@st.cache_resource
def load_yield_model() -> tuple[Any, ServiceStatus]:
    path = PROJECT_ROOT / "models" / "yield_lgbm.joblib"
    try:
        if not path.is_file():
            return None, ServiceStatus("unavailable", f"Missing artifact: {path}")
        return joblib.load(path), ServiceStatus("ready")
    except Exception as exc:
        return None, ServiceStatus("unavailable", f"Could not load yield model: {exc}")


@st.cache_resource
def load_yield_feature_metadata() -> tuple[dict[str, Any] | None, ServiceStatus]:
    path = PROJECT_ROOT / "models" / "yield_features.json"
    try:
        if not path.is_file():
            return None, ServiceStatus("unavailable", f"Missing artifact: {path}")
        metadata = json.loads(path.read_text(encoding="utf-8"))
        required = {"feature_columns", "categorical_columns", "target_column"}
        missing = required.difference(metadata)
        if missing:
            return None, ServiceStatus(
                "invalid",
                f"Yield metadata missing fields: {sorted(missing)}",
            )
        return metadata, ServiceStatus("ready")
    except Exception as exc:
        return None, ServiceStatus("unavailable", f"Could not load yield metadata: {exc}")


@st.cache_data
def load_yield_data() -> tuple[pd.DataFrame | None, ServiceStatus]:
    path = PROJECT_ROOT / "data" / "processed" / "yield_2013_2025_clean.csv"
    try:
        if not path.is_file():
            return None, ServiceStatus("unavailable", f"Missing optional history: {path}")
        return pd.read_csv(path), ServiceStatus("ready")
    except Exception as exc:
        return None, ServiceStatus("unavailable", f"Could not load yield history: {exc}")


@st.cache_data
def load_processed_suitability_tables() -> tuple[dict[str, pd.DataFrame], dict[str, ServiceStatus]]:
    processed = PROJECT_ROOT / "data" / "processed"
    tables: dict[str, pd.DataFrame] = {}
    statuses: dict[str, ServiceStatus] = {}
    required = {
        "calendar": "crop_calendar_pjtsau.csv",
        "rotation_rules": "rotation_rules.csv",
        "soil": "soil_5_districts_clean.csv",
    }
    for key, filename in required.items():
        path = processed / filename
        try:
            if not path.is_file():
                statuses[key] = ServiceStatus("unavailable", f"Missing: {path}")
                continue
            tables[key] = pd.read_csv(path)
            statuses[key] = ServiceStatus("ready")
        except Exception as exc:
            statuses[key] = ServiceStatus("unavailable", f"Could not load {filename}: {exc}")
    return tables, statuses


def get_available_districts() -> list[str]:
    tables, _ = load_processed_suitability_tables()
    if "soil" not in tables:
        return []
    column = "parent_district_5"
    if column not in tables["soil"].columns:
        return []
    return sorted(tables["soil"][column].dropna().astype(str).unique())


def get_available_seasons() -> list[str]:
    tables, _ = load_processed_suitability_tables()
    if "calendar" not in tables:
        return []
    column = "season"
    if column not in tables["calendar"].columns:
        return []
    return sorted(tables["calendar"][column].dropna().astype(str).unique())


def get_available_crops() -> list[str]:
    tables, _ = load_processed_suitability_tables()
    if "calendar" not in tables:
        return []
    column = "crop"
    if column not in tables["calendar"].columns:
        return []
    return sorted(tables["calendar"][column].dropna().astype(str).unique())


def get_district_soil_defaults(district: str) -> dict[str, Any]:
    tables, statuses = load_processed_suitability_tables()
    if "soil" not in tables:
        return {"status": "unavailable", "error": statuses["soil"].error}
    soil = tables["soil"]
    if "parent_district_5" not in soil.columns:
        return {"status": "unavailable", "error": "Soil district column missing"}
    rows = soil.loc[soil["parent_district_5"].astype(str) == district]
    if rows.empty:
        return {"status": "unavailable", "error": f"No soil defaults for {district}"}
    return {"status": "ready", "rows": rows.to_dict(orient="records")}


def run_suitability(
    district: str,
    season: str,
    prev_crop: str | None = None,
    soil_inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run suitability and attach explicit missing-data flags."""

    del soil_inputs
    crops = get_available_crops()
    if not crops:
        return {"status": "unavailable", "records": [], "flags": ["SUITABILITY_DATA_UNAVAILABLE"]}
    try:
        frame = evaluate_candidates(
            district=district,
            season=season,
            crops=crops,
            prev_crop=prev_crop,
            processed_dir=PROJECT_ROOT / "data" / "processed",
        )
        records: list[dict[str, Any]] = []
        for item in frame.to_dict(orient="records"):
            item["missing_data_flags"] = [
                code
                for code in item.get("reason_codes", [])
                if code.endswith("_MISSING") or code == "SOIL_DEFICIENCY_FLAG"
            ]
            records.append(item)
        return {"status": "ready", "records": records, "flags": []}
    except Exception as exc:
        return {"status": "unavailable", "records": [], "flags": ["SUITABILITY_ERROR"], "error": str(exc)}


def run_price_forecast(
    district: str,
    crop: str,
    horizon: int = 1,
) -> dict[str, Any]:
    """Call Harshini's forecast backend and preserve unavailable bands."""

    try:
        sowing_date = pd.Timestamp.today() + pd.DateOffset(months=horizon)
        result = _forecast_price(district, crop, sowing_date)
        low = result.get("lower_80")
        mid = result.get("forecast")
        high = result.get("upper_80")
        if low is None or mid is None or high is None:
            return normalize_price_band()
        return normalize_price_band(low, mid, high, "forecast")
    except (KeyError, TypeError, ValueError) as exc:
        result = normalize_price_band()
        result["error"] = str(exc)
        return result


def run_optimization(
    district: str,
    start_season: str,
    num_seasons: int = 3,
    prev_crop: str | None = None,
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Explicitly report that the Step 6 backend is not yet available."""

    return {
        "status": "optimizer_unavailable",
        "error": "Vinisha's optimize_rotation backend is not merged.",
        "plans": [],
        "request": {
            "district": district,
            "start_season": start_season,
            "num_seasons": num_seasons,
            "prev_crop": prev_crop,
            "constraints": constraints,
        },
    }


def enrich_plans_with_xai(
    plans: Iterable[dict[str, Any]],
    yield_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    plan_rows = list(plans)
    if yield_df is None:
        yield_df, status = load_yield_data()
        if yield_df is None:
            yield_df = pd.DataFrame()
    else:
        status = ServiceStatus("ready")

    shap_rows: list[dict[str, Any]] = []
    try:
        if not yield_df.empty:
            shap_rows = explain_yield_rows(yield_df, project_root=PROJECT_ROOT)
    except Exception as exc:
        shap_rows = [{"status": "unavailable", "status_reason": str(exc)}]

    enriched: list[dict[str, Any]] = []
    for index, plan in enumerate(plan_rows):
        reason_codes = plan.get("reason_codes") or []
        price_band = plan.get("price_band")
        signals = normalize_leg_signals(
            plan.get("status", "ineligible"),
            plan.get("rule_score", 0.0),
            reason_codes,
            price_band,
        )
        shap_row = shap_rows[index] if index < len(shap_rows) else None
        explanation = generate_leg_explanation(plan, shap_row, signals)
        enriched.append({**plan, "normalized_signals": signals, "xai": explanation})

    return enriched


def run_full_pipeline(
    district: str,
    season: str,
    prev_crop: str | None = None,
    soil_inputs: dict[str, Any] | None = None,
    num_seasons: int = 3,
) -> dict[str, Any]:
    suitability = run_suitability(district, season, prev_crop, soil_inputs)
    crop = ""
    if suitability["records"]:
        crop = str(suitability["records"][0].get("crop", ""))
    price = run_price_forecast(district, crop)
    optimization = run_optimization(
        district,
        season,
        num_seasons=num_seasons,
        prev_crop=prev_crop,
        constraints=soil_inputs,
    )
    plans = enrichment = []
    if optimization.get("plans"):
        plans = enrich_plans_with_xai(optimization["plans"])
    summary = generate_plan_summary(plans) if plans else None
    return {
        "status": "ready",
        "suitability": suitability,
        "price": price,
        "active_crop": crop,
        "optimization": optimization,
        "plans": plans,
        "plan_summary": summary,
    }


def explain_yield(df: pd.DataFrame, top_k: int = 3) -> list[dict[str, Any]]:
    return explain_yield_rows(df, top_k=top_k, project_root=PROJECT_ROOT)


def leg_explanation(
    leg_record: dict[str, Any],
    shap_row: dict[str, Any] | None = None,
    normalized_signals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return generate_leg_explanation(leg_record, shap_row, normalized_signals)


def plan_summary(
    legs: list[dict[str, Any]],
    plan_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return generate_plan_summary(legs, plan_meta)
