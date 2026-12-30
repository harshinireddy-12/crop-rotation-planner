"""Plotly chart helpers for the Streamlit application."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go


def build_plan_comparison_chart(plans: list[dict[str, Any]]) -> go.Figure | None:
    if not plans:
        return None

    ranks = [str(plan.get("rank", index + 1)) for index, plan in enumerate(plans)]
    profits = [plan.get("expected_profit") for plan in plans]
    spreads = [
        plan.get("band_width")
        or plan.get("price_band", {}).get("band_width")
        for plan in plans
    ]
    fig = go.Figure()
    valid_profits = [value is not None for value in profits]
    if any(valid_profits):
        fig.add_trace(
            go.Bar(
                name="Expected profit",
                x=ranks,
                y=[float(value) if value is not None else None for value in profits],
                offsetgroup="profit",
            )
        )
    valid_spreads = [value is not None for value in spreads]
    if any(valid_spreads):
        fig.add_trace(
            go.Bar(
                name="Price-band spread",
                x=ranks,
                y=[float(value) if value is not None else None for value in spreads],
                offsetgroup="spread",
            )
        )
    if not valid_profits and not valid_spreads:
        return None
    fig.update_layout(
        title="Top-3 plan profit and uncertainty comparison",
        xaxis_title="Rank",
        template="plotly_white",
        barmode="group",
    )
    return fig


def build_price_forecast_chart(
    forecast_records: list[dict[str, Any]],
    crop_name: str,
) -> go.Figure | None:
    records = [record for record in forecast_records if record.get("price_source_status") == "forecast"]
    if not records:
        return None

    valid = [
        record
        for record in records
        if record.get("price_low") is not None
        and record.get("price_mid") is not None
        and record.get("price_high") is not None
    ]
    if not valid:
        return None

    valid.sort(key=lambda item: str(item.get("month", item.get("harvest_month", ""))))
    months = [str(record.get("month", record.get("harvest_month", ""))) for record in valid]
    low = [float(record["price_low"]) for record in valid]
    mid = [float(record["price_mid"]) for record in valid]
    high = [float(record["price_high"]) for record in valid]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=months, y=low, mode="lines", line={"width": 0}, showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=months,
            y=high,
            mode="lines",
            fill="tonexty",
            line={"width": 0},
            name="Forecast band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=months,
            y=mid,
            mode="lines+markers",
            name="Midpoint",
        )
    )
    fig.update_layout(
        title=f"{crop_name} price forecast",
        xaxis_title="Period",
        yaxis_title="Price (₹/qtl)",
        template="plotly_white",
    )
    return fig


def build_local_shap_bar_chart(
    shap_row: dict[str, Any] | None,
    title: str | None = None,
) -> go.Figure | None:
    if not shap_row or shap_row.get("status") == "unavailable":
        return None

    items = [
        *(shap_row.get("top_positive") or []),
        *(shap_row.get("top_negative") or []),
    ]
    if not items:
        return None

    fig = go.Figure(
        go.Bar(
            x=[float(item["shap_value"]) for item in items],
            y=[str(item["feature"]) for item in items],
            orientation="h",
            marker_color=[
                "#2e7d32" if float(item["shap_value"]) >= 0 else "#c62828"
                for item in items
            ],
        )
    )
    fig.update_layout(
        title=title or "Local SHAP yield drivers",
        xaxis_title="SHAP delta",
        template="plotly_white",
    )
    return fig


def price_forecast_band_chart(forecast: dict[str, Any]) -> go.Figure:
    low = forecast.get("price_low", forecast.get("lower_80"))
    mid = forecast.get("price_mid", forecast.get("forecast"))
    high = forecast.get("price_high", forecast.get("upper_80"))

    fig = go.Figure()
    if low is None or mid is None or high is None:
        fig.add_annotation(
            text="Price forecast unavailable",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[0, 1, 2],
                y=[float(low), float(mid), float(high)],
                mode="lines+markers",
                name="80% band",
                text=["Low", "Midpoint", "High"],
            )
        )
    fig.update_layout(
        title="Price forecast band",
        yaxis_title="INR/quintal",
        xaxis={"visible": False},
        template="plotly_white",
    )
    return fig


def plan_profit_chart(plans: list[dict[str, Any]]) -> go.Figure:
    rows = pd.DataFrame(plans)
    if rows.empty or "expected_profit" not in rows.columns:
        fig = go.Figure()
        fig.add_annotation(text="No optimizer plans available", x=0.5, y=0.5, showarrow=False)
        return fig

    fig = go.Figure(
        go.Bar(
            x=rows.get("rank", range(len(rows))).astype(str),
            y=pd.to_numeric(rows["expected_profit"], errors="coerce"),
            text=rows.get("crop", ""),
            name="Expected profit",
        )
    )
    fig.update_layout(
        title="Plan profit comparison",
        xaxis_title="Plan rank",
        yaxis_title="Expected profit",
        template="plotly_white",
    )
    return fig


def shap_bar_chart(shap_row: dict[str, Any]) -> go.Figure:
    figure = build_local_shap_bar_chart(shap_row)
    if figure is not None:
        return figure
    figure = go.Figure()
    figure.add_annotation(
        text="SHAP explanation unavailable",
        x=0.5,
        y=0.5,
        showarrow=False,
    )
    return figure
