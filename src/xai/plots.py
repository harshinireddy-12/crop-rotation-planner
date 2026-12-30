"""Generate publication-ready XAI plots for the held-out yield split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.suitability.rules import evaluate_candidates
from src.xai.yield_shap import (
    compute_global_shap_summary,
    explain_yield_rows,
)


def _held_out_rows(df: pd.DataFrame, test_years: list[str]) -> pd.DataFrame:
    if "year" not in df.columns:
        raise ValueError("Yield data missing required year column")
    year_starts = df["year"].astype(str).str.extract(r"^(\d{4})", expand=False)
    held_out = df.loc[year_starts.isin(test_years)].copy()
    if held_out.empty:
        raise ValueError(f"No yield rows found for held-out years: {test_years}")
    return held_out


def _representative_pair(
    held_out: pd.DataFrame,
    status: str,
    processed_dir: Path,
) -> tuple[pd.Series, dict[str, Any]]:
    preferred_districts = ("Warangal", "Nizamabad")
    candidates: list[tuple[pd.Series, dict[str, Any]]] = []

    for _, row in held_out.iterrows():
        decision = evaluate_candidates(
            str(row["district"]),
            str(row["season"]),
            [str(row["crop"])],
            None,
            processed_dir,
        )
        if decision.empty:
            continue
        record = decision.iloc[0].to_dict()
        if record.get("status") == status:
            candidates.append((row, record))

    if not candidates:
        raise ValueError(f"No held-out row produced suitability status: {status}")

    for district in preferred_districts:
        for row, record in candidates:
            if str(row["district"]).strip().lower() == district.lower():
                return row, record
    return candidates[0]


def _save_signed_bar(
    shap_row: dict[str, Any],
    title: str,
    path: Path,
) -> None:
    items = [
        *[
            (item["feature"], float(item["shap_value"]))
            for item in shap_row.get("top_positive", [])
        ],
        *[
            (item["feature"], float(item["shap_value"]))
            for item in shap_row.get("top_negative", [])
        ],
    ]
    if not items:
        raise ValueError(f"No SHAP features available for {title}")

    labels = [item[0] for item in items]
    values = [item[1] for item in items]
    colors = ["#2E7D32" if value >= 0 else "#C62828" for value in values]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels[::-1], values[::-1], color=colors[::-1])
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("SHAP contribution to predicted yield")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_xai_plots(
    project_root: Path | None = None,
    out_dir: str | Path = "reports/figures",
) -> dict[str, Path]:
    """Generate global and representative local SHAP plots."""

    root = project_root or Path(__file__).resolve().parents[2]
    output_dir = root / out_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = json.loads(
        (root / "models" / "yield_metrics.json").read_text(encoding="utf-8")
    )
    test_years = list(metrics["split"]["test_years"])
    yield_df = pd.read_csv(root / "data" / "processed" / "yield_2013_2025_clean.csv")
    held_out = _held_out_rows(yield_df, test_years)

    summary = compute_global_shap_summary(
        held_out,
        out_dir=output_dir,
        project_root=root,
    )
    global_path = output_dir / "yield_shap_global_bar.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_data = summary.iloc[::-1]
    ax.barh(
        plot_data["feature"],
        plot_data["mean_abs_shap"],
        color="#2F5597",
    )
    ax.set_xlabel("mean(|SHAP value|)")
    ax.set_ylabel("Feature")
    ax.set_title(f"Held-out yield SHAP importance ({', '.join(test_years)})")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(global_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    explanations = explain_yield_rows(held_out, top_k=3, project_root=root)
    explanation_by_index = {
        int(row["row_index"]): row for row in explanations
    }

    eligible_row, eligible_decision = _representative_pair(
        held_out,
        "eligible",
        root / "data" / "processed",
    )
    caution_row, caution_decision = _representative_pair(
        held_out,
        "caution",
        root / "data" / "processed",
    )

    eligible_index = held_out.index.get_loc(held_out.index[
        (held_out["district"] == eligible_row["district"])
        & (held_out["crop"] == eligible_row["crop"])
        & (held_out["season"] == eligible_row["season"])
    ][0])
    caution_index = held_out.index.get_loc(held_out.index[
        (held_out["district"] == caution_row["district"])
        & (held_out["crop"] == caution_row["crop"])
        & (held_out["season"] == caution_row["season"])
    ][0])

    eligible_path = output_dir / "yield_shap_local_eligible.png"
    caution_path = output_dir / "yield_shap_local_caution.png"
    _save_signed_bar(
        explanation_by_index[eligible_index],
        f"Local SHAP: eligible {eligible_row['district']} / {eligible_row['crop']} "
        f"/ {eligible_row['season']}",
        eligible_path,
    )
    _save_signed_bar(
        explanation_by_index[caution_index],
        f"Local SHAP: caution {caution_row['district']} / {caution_row['crop']} "
        f"/ {caution_row['season']}",
        caution_path,
    )

    print(
        "Eligible pair:",
        eligible_decision["district"],
        eligible_decision["crop"],
        eligible_decision["season"],
    )
    print(
        "Caution pair:",
        caution_decision["district"],
        caution_decision["crop"],
        caution_decision["season"],
    )
    return {
        "yield_shap_global_bar.png": global_path,
        "yield_shap_local_eligible.png": eligible_path,
        "yield_shap_local_caution.png": caution_path,
    }


def main() -> None:
    for name, path in generate_xai_plots().items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
