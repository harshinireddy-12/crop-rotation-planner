"""Telangana Crop Rotation Planner Streamlit entrypoint."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.charts import (
    build_local_shap_bar_chart,
    build_plan_comparison_chart,
    build_price_forecast_chart,
)
from app.pdf_export import build_rotation_report_pdf
from app.services import (
    get_available_crops,
    get_available_districts,
    get_available_seasons,
    get_district_soil_defaults,
    run_full_pipeline,
)


DEFAULT_DISTRICTS = [
    "Nizamabad",
    "Warangal",
    "Karimnagar",
    "Nalgonda",
    "Mahabubnagar",
]


def _initialize_session_state() -> None:
    for key, default in {
        "plans_result": None,
        "last_inputs": None,
        "run_id": 0,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default


def _district_options() -> list[str]:
    available = get_available_districts()
    return [district for district in DEFAULT_DISTRICTS if district in available] or available


def _season_options() -> list[str]:
    available = get_available_seasons()
    preferred = ["Kharif", "Rabi", "Yasangi"]
    return [season for season in preferred if season in available] or available


def _crop_options() -> list[str]:
    crops = get_available_crops()
    return sorted(crops)


def _soil_overrides(district: str) -> dict[str, Any]:
    defaults = get_district_soil_defaults(district)
    if defaults.get("status") != "ready":
        st.caption(f"Unverified / Missing: {defaults.get('error', 'soil defaults unavailable')}")
        return {}

    rows = defaults.get("rows", [])
    numeric_fields = [
        column
        for column in rows[0]
        if column not in {"parent_district_5", "nutrient_level"}
        and not column.endswith("_id")
    ]
    overrides: dict[str, Any] = {}
    for field in numeric_fields[:4]:
        values = [row.get(field) for row in rows if row.get(field) is not None]
        label = f"{field} ({len(values)} district value(s))"
        if not values:
            st.caption(f"{field}: Unverified / Missing")
            continue
        override = st.text_input(label, value="")
        if override.strip():
            try:
                overrides[field] = float(override)
            except ValueError:
                st.warning(f"{field}: enter a numeric value or leave blank.")
    return overrides


def _data_warnings(result: dict[str, Any]) -> None:
    warnings: list[str] = []
    suitability = result.get("suitability", {})
    if suitability.get("status") != "ready":
        warnings.append(suitability.get("error") or "Suitability data unavailable")

    price = result.get("price", {})
    if price.get("price_source_status") != "forecast":
        warnings.append("PRICE_BAND_UNAVAILABLE")

    optimization = result.get("optimization", {})
    if optimization.get("status") == "optimizer_unavailable":
        warnings.append("Optimizer unavailable: Step 6 backend is not merged")

    for warning in warnings:
        st.warning(warning)


def _render_tabs(result: dict[str, Any]) -> None:
    top3, forecast, xai, export = st.tabs(
        [
            "Top-3 Plan Comparison",
            "Forecast Charts",
            "SHAP & XAI Explanations",
            "Export Report",
        ]
    )

    with top3:
        plans = result.get("plans", [])
        if plans:
            columns = st.columns(3)
            for index, plan in enumerate(plans[:3]):
                profit = plan.get("expected_profit")
                statuses = plan.get("statuses") or []
                with columns[index]:
                    st.metric(
                        f"Rank {plan.get('rank', index + 1)}",
                        "Unavailable" if profit is None else f"₹{float(profit):,.0f}",
                    )
                    st.write(" -> ".join(str(item) for item in plan.get("season_sequence", [])))
                    for status in statuses:
                        st.badge(str(status), color="green")
            chart = build_plan_comparison_chart(plans[:3])
            if chart is not None:
                st.plotly_chart(chart, use_container_width=True)
            else:
                st.info("Profit and uncertainty comparison unavailable.")
            st.dataframe(plans, use_container_width=True)
        else:
            st.info("No optimizer plans are available yet. Step 6 integration is pending.")

    with forecast:
        price = result.get("price", {})
        crop_name = result.get("active_crop", "Selected crop")
        chart = build_price_forecast_chart(
            [price] if price.get("price_source_status") == "forecast" else [],
            crop_name,
        )
        if chart is None:
            st.warning("PRICE_BAND_UNAVAILABLE: price forecast band is unavailable.")
        else:
            st.plotly_chart(chart, use_container_width=True)

    with xai:
        summary = result.get("plan_summary")
        if summary:
            st.subheader(summary.get("headline", "Plan summary"))
            st.write("Strengths: " + ", ".join(summary.get("key_strengths", [])))
            st.write("Trade-offs: " + ", ".join(summary.get("primary_trade_offs", [])))
            if summary.get("data_gaps_clause"):
                st.warning(summary["data_gaps_clause"])
        else:
            st.info("No plan-level XAI summary is available.")

        global_plot = Path("reports/figures/yield_shap_global_bar.png")
        if global_plot.is_file():
            st.image(str(global_plot), caption="Global held-out yield SHAP importance")
        else:
            st.info("Global SHAP plot is not present.")

        for leg in result.get("plans", [])[:1]:
            for index, leg_row in enumerate(leg.get("legs", [])):
                st.markdown(f"**Leg {index + 1}:** {leg_row.get('sentence', 'No sentence available')}")
                if leg_row.get("data_gaps_clause"):
                    st.warning(leg_row["data_gaps_clause"])
                shap_figure = build_local_shap_bar_chart(
                    leg_row.get("shap_row"),
                    title=f"Leg {index + 1} SHAP",
                )
                if shap_figure is None:
                    st.info("SHAP explanation unavailable for this leg.")
                else:
                    st.plotly_chart(shap_figure, use_container_width=True)

    with export:
        active = st.session_state["last_inputs"]
        summary = result.get("plan_summary") or {}
        st.write(summary.get("headline", "No plan summary available"))
        st.write(
            "District: "
            f"{active['district']} | Starting season: {active['season']} | "
            f"Horizon: {active['horizon']} seasons"
        )
        if summary.get("data_gaps_clause"):
            st.warning(summary["data_gaps_clause"])
        pdf_bytes = build_rotation_report_pdf(
            active,
            result,
            chart_paths=[Path("reports/figures/yield_shap_global_bar.png")],
        )
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=f"crop_rotation_{active['district']}_{active['season']}.pdf",
            mime="application/pdf",
        )


st.set_page_config(
    page_title="Telangana Crop Rotation Planner",
    page_icon="🌾",
    layout="wide",
)
_initialize_session_state()

st.title("Telangana Crop Rotation Planner")
st.info(
    "Simulated decision support only. Results are model-based and are not guaranteed "
    "farm income."
)

district_options = _district_options()
season_options = _season_options()
crop_options = _crop_options()

with st.sidebar:
    st.header("Rotation inputs")
    with st.form("rotation_inputs_form"):
        district = st.selectbox(
            "District",
            district_options,
            index=0 if district_options else None,
        )
        season = st.selectbox(
            "Starting season",
            season_options,
            index=0 if season_options else None,
        )
        horizon = st.selectbox("Planning horizon", [2, 3])
        previous_crop = st.selectbox(
            "Previous crop",
            ["None (first season)", *crop_options],
            index=0,
        )

        with st.expander("Optional soil profile"):
            soil_overrides = _soil_overrides(district)
            st.caption("Unverified / Missing fields are never filled with 0.")

        submitted = st.form_submit_button(
            "Generate Rotation Plans",
            type="primary",
        )

if submitted:
    prev_crop = None if previous_crop.startswith("None") else previous_crop
    try:
        result = run_full_pipeline(
            district=district,
            season=season,
            prev_crop=prev_crop,
            soil_inputs=soil_overrides,
            num_seasons=horizon,
        )
        st.session_state["plans_result"] = result
        st.session_state["last_inputs"] = {
            "district": district,
            "season": season,
            "horizon": horizon,
            "previous_crop": prev_crop,
            "soil_overrides": soil_overrides,
        }
        st.session_state["run_id"] += 1
    except Exception as exc:
        st.error(f"Pipeline failed safely: {exc}")

result = st.session_state["plans_result"]
if result is None:
    st.info("Configure the sidebar and select Generate Rotation Plans to begin.")
else:
    active = st.session_state["last_inputs"]
    st.caption(
        f"Active inputs: {active['district']} | {active['season']} | "
        f"{active['horizon']} seasons | previous crop: "
        f"{active['previous_crop'] or 'None (first season)'}"
    )
    _data_warnings(result)
    _render_tabs(result)
