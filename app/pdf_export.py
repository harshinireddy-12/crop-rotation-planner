"""In-memory PDF report generation for the Streamlit application."""

from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _text(value: Any) -> str:
    if value is None or value == "":
        return "Missing / Unverified"
    return str(value)


def _profit(value: Any) -> str:
    if value is None:
        return "Unavailable"
    try:
        return f"Rs. {float(value):,.0f}"
    except (TypeError, ValueError):
        return "Unavailable"


def _soil_table(inputs: dict[str, Any]) -> Table:
    soil = inputs.get("soil_profile") or inputs.get("soil_overrides") or {}
    rows = [["Parameter", "Value"]]
    for key in ("N", "P", "K", "pH", "soil_type", "nutrient_level"):
        rows.append([key, _text(soil.get(key))])
    if len(rows) == 1:
        rows.append(["Soil profile", "Missing / Unverified"])
    table = Table(rows, colWidths=[55 * mm, 85 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F5597")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def build_rotation_report_pdf(
    inputs: dict[str, Any],
    plans_result: dict[str, Any],
    chart_paths: list[str | Path] | None = None,
) -> bytes:
    """Build a clean report entirely in memory and return raw PDF bytes."""

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1F4E79"),
    )
    warning_style = ParagraphStyle(
        "Warning",
        parent=styles["BodyText"],
        backColor=colors.HexColor("#FFF2CC"),
        borderColor=colors.HexColor("#BF9000"),
        borderWidth=1,
        borderPadding=6,
    )
    story: list[Any] = [
        Paragraph("Telangana Profit-Optimized Crop Rotation Report", title_style),
        Spacer(1, 6),
        Paragraph(
            f"District: {_text(inputs.get('district'))} | "
            f"Starting season: {_text(inputs.get('season'))} | "
            f"Planning horizon: {_text(inputs.get('horizon'))} seasons | "
            f"Previous crop: {_text(inputs.get('previous_crop'))} | "
            f"Generated: {date.today().isoformat()}",
            styles["Normal"],
        ),
        Spacer(1, 8),
        Paragraph(
            "Model-based / simulated decision support — not guaranteed farm income "
            "or agronomic certification.",
            warning_style,
        ),
        Spacer(1, 10),
        Paragraph("Selected Inputs and Soil Profile", styles["Heading2"]),
        _soil_table(inputs),
        Spacer(1, 10),
        Paragraph("Top-3 Multi-Season Plan Comparison", styles["Heading2"]),
    ]

    plans = plans_result.get("plans") or []
    plan_rows = [["Rank", "Season-by-Season Crop Sequence", "Expected Profit", "Suitability Status"]]
    for index, plan in enumerate(plans[:3]):
        sequence = plan.get("season_sequence") or plan.get("legs") or []
        if isinstance(sequence, list):
            sequence_text = " -> ".join(
                str(item.get("crop", item) if isinstance(item, dict) else item)
                for item in sequence
            )
        else:
            sequence_text = str(sequence)
        statuses = plan.get("statuses") or plan.get("suitability_status") or "Unavailable"
        if isinstance(statuses, list):
            statuses = ", ".join(str(status) for status in statuses)
        plan_rows.append(
            [
                str(plan.get("rank", index + 1)),
                sequence_text or "Unavailable",
                _profit(plan.get("expected_profit")),
                statuses,
            ]
        )
    if len(plan_rows) == 1:
        plan_rows.append(["Unavailable", "Unavailable", "Unavailable", "Unavailable"])
    plan_table = Table(plan_rows, repeatRows=1, colWidths=[14 * mm, 67 * mm, 32 * mm, 37 * mm])
    plan_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4472C4")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([plan_table, Spacer(1, 10)])

    summary = plans_result.get("plan_summary") or {}
    story.append(Paragraph("Plain-Language XAI Summary", styles["Heading2"]))
    story.append(Paragraph(_text(summary.get("headline")), styles["BodyText"]))

    sentences: list[str] = []
    for leg in (summary.get("leg_explanations") or []):
        sentence = leg.get("sentence")
        if sentence:
            sentences.append(sentence)
    if not sentences:
        sentences = ["No plan-level explanation is available."]
    for sentence in sentences:
        story.append(Paragraph(sentence, styles["BodyText"]))
        story.append(Spacer(1, 4))

    gaps = summary.get("data_gaps_clause") or ""
    if not gaps:
        price = plans_result.get("price") or {}
        if price.get("price_source_status") != "forecast":
            gaps = "Data gaps: PRICE_BAND_UNAVAILABLE."
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            f"Data gaps / Warnings: {gaps or 'None reported.'}",
            warning_style,
        )
    )

    for chart_path in chart_paths or []:
        path = Path(chart_path)
        if path.is_file():
            try:
                story.append(Spacer(1, 8))
                image = Image(str(path), width=160 * mm)
                image.hAlign = "CENTER"
                story.append(image)
            except Exception:
                continue

    document.build(story)
    return buffer.getvalue()


def build_pdf_report(
    title: str,
    sentences: list[str],
    plan_summary: dict[str, Any] | None = None,
) -> bytes:
    """Compatibility wrapper for callers that only provide text."""

    result = {
        "plans": [],
        "plan_summary": plan_summary or {"headline": title, "leg_explanations": []},
        "price": {},
    }
    inputs = {"district": "Unavailable", "season": "Unavailable", "horizon": "Unavailable"}
    return build_rotation_report_pdf(inputs, result)
