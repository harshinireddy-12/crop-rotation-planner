from __future__ import annotations

from pathlib import Path

import pandas as pd

from ._common import EVALUATION_TYPE, OUTPUT_DIR, write_csv
from .run_profit_backtest import BLOCKING_REASONS
from ._common import (
    build_walk_forward_windows,
    load_observed_prices,
    load_rotation_rules,
)


ABLATIONS = (
    "full_system",
    "no_price_forecast",
    "no_rotation_rules",
    "no_soil_term",
)
ABLATION_DEFINITIONS = {
    "full_system": "All optimizer components enabled.",
    "no_price_forecast": (
        "Use last-season observed price; use a past-only historical mean if unavailable."
    ),
    "no_rotation_rules": (
        "Disable monoculture bans, forbidden pairs, and cooldown constraints."
    ),
    "no_soil_term": "Set soil_bonus_value to zero.",
}


def build_ablation_rows() -> pd.DataFrame:
    prices = load_observed_prices()
    rules = load_rotation_rules()
    windows = build_walk_forward_windows(prices, rules)
    reasons = " | ".join(BLOCKING_REASONS)
    rows: list[dict[str, object]] = []
    for window in windows:
        for variant in ABLATIONS:
            rows.append(
                {
                    **{
                        key: value
                        for key, value in window.items()
                        if key != "scoreable_crops"
                    },
                    "ablation": variant,
                    "ablation_definition": ABLATION_DEFINITIONS[variant],
                    "simulated_net_profit_inr_ha": None,
                    "profit_delta_vs_full_system_inr_ha": None,
                    "profit_delta_vs_full_system_pct": None,
                    "monoculture_violation_rate_pct": None,
                    "legume_pulse_inclusion_rate_pct": None,
                    "cost_status": "uncovered_no_public_download",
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
        "ablation",
        "ablation_definition",
        "simulated_net_profit_inr_ha",
        "profit_delta_vs_full_system_inr_ha",
        "profit_delta_vs_full_system_pct",
        "monoculture_violation_rate_pct",
        "legume_pulse_inclusion_rate_pct",
        "cost_status",
        "evaluation_status",
        "blocking_reasons",
        "evaluation_type",
    ]
    return pd.DataFrame(rows, columns=columns)


def run_ablations(output_path: Path | None = None) -> pd.DataFrame:
    result = build_ablation_rows()
    write_csv(result, output_path or OUTPUT_DIR / "ablation_simulated_results.csv")
    return result


def main() -> None:
    result = run_ablations()
    print(
        f"Shared walk-forward windows: {result['window_id'].nunique()}; "
        "profit deltas and rates: unavailable (required inputs missing)."
    )


if __name__ == "__main__":
    main()

