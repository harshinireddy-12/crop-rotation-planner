from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ._common import (
    EVALUATION_TYPE,
    OUTPUT_DIR,
    build_walk_forward_windows,
    load_observed_prices,
    load_rotation_rules,
    write_csv,
)


STRATEGIES = (
    "full_optimizer",
    "suitability_only",
    "farmer_habit",
    "last_season_price",
)
STRATEGY_DEFINITIONS = {
    "full_optimizer": "Full optimizer strategy; backend not present in this workspace.",
    "suitability_only": "Rank candidates by suitability score only.",
    "farmer_habit": "Repeat the dominant historical farmer crop sequence.",
    "last_season_price": "Optimize with the previous season's observed price.",
}
BLOCKING_REASONS = (
    "No public cultivation-cost dataset is present; net profit cannot be calculated.",
    "No historical yield input dataset is present to supply all saved yield-model features.",
    "The crop-rotation optimizer backend is not implemented in this workspace.",
    "No historical farmer crop-sequence data is present for the farmer_habit baseline.",
)


def build_backtest_rows() -> pd.DataFrame:
    prices = load_observed_prices()
    rules = load_rotation_rules()
    windows = build_walk_forward_windows(prices, rules)
    reasons = " | ".join(BLOCKING_REASONS)
    rows: list[dict[str, object]] = []
    for window in windows:
        uncovered = {
            crop: "uncovered_no_public_download"
            for crop in window["scoreable_crops"]
        }
        for strategy in STRATEGIES:
            rows.append(
                {
                    **{
                        key: value
                        for key, value in window.items()
                        if key != "scoreable_crops"
                    },
                    "strategy": strategy,
                    "strategy_definition": STRATEGY_DEFINITIONS[strategy],
                    "scoreable_crops": "|".join(window["scoreable_crops"]),
                    "cost_status_by_crop": json.dumps(uncovered, sort_keys=True),
                    "cost_data_status": "uncovered_no_public_download",
                    "mean_simulated_net_profit_inr_ha": None,
                    "simulated_net_profit_inr_ha": None,
                    "profit_delta_vs_suitability_only_inr_ha": None,
                    "profit_delta_vs_suitability_only_pct": None,
                    "profit_delta_vs_farmer_habit_inr_ha": None,
                    "profit_delta_vs_farmer_habit_pct": None,
                    "profit_delta_vs_last_season_price_inr_ha": None,
                    "profit_delta_vs_last_season_price_pct": None,
                    "win_rate_pct": None,
                    "icar_pjtsau_rule_compliance_rate_pct": None,
                    "evaluation_status": "blocked_missing_required_inputs",
                    "blocking_reasons": reasons,
                    "evaluation_type": EVALUATION_TYPE,
                }
            )

    columns = [
        "window_id",
        "district",
        "year",
        "season",
        "season_local_name",
        "cutoff_date",
        "strategy",
        "strategy_definition",
        "scoreable_crops",
        "cost_status_by_crop",
        "cost_data_status",
        "mean_simulated_net_profit_inr_ha",
        "simulated_net_profit_inr_ha",
        "profit_delta_vs_suitability_only_inr_ha",
        "profit_delta_vs_suitability_only_pct",
        "profit_delta_vs_farmer_habit_inr_ha",
        "profit_delta_vs_farmer_habit_pct",
        "profit_delta_vs_last_season_price_inr_ha",
        "profit_delta_vs_last_season_price_pct",
        "win_rate_pct",
        "icar_pjtsau_rule_compliance_rate_pct",
        "evaluation_status",
        "blocking_reasons",
        "evaluation_type",
    ]
    return pd.DataFrame(rows, columns=columns)


def run_backtest(output_path: Path | None = None) -> pd.DataFrame:
    result = build_backtest_rows()
    write_csv(result, output_path or OUTPUT_DIR / "backtest_simulated_profit.csv")
    return result


def main() -> None:
    result = run_backtest()
    print(
        f"Walk-forward windows: {result['window_id'].nunique()}; "
        "simulated net profit: unavailable (public cost/yield/optimizer inputs missing)."
    )


if __name__ == "__main__":
    main()

