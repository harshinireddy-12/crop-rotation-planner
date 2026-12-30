import pandas as pd

from evaluation._common import load_observed_prices
from evaluation.run_forecast_bench import _latest_selection_target
from evaluation.run_ablations import build_ablation_rows
from evaluation.run_profit_backtest import build_backtest_rows


def test_price_loader_excludes_flagged_imputed_months(tmp_path):
    source = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "district": ["Nizamabad", "Nizamabad", "Nizamabad"],
            "crop": ["Maize", "Maize", "Maize"],
            "month_start": ["2020-01-01", "2020-02-01", "2020-03-01"],
            "modal_price": [1000, 1100, 1200],
            "is_imputed": [False, True, False],
        }
    ).to_csv(source, index=False)

    observed = load_observed_prices(source)

    assert observed["month_start"].dt.month.tolist() == [1, 3]
    assert observed["modal_price"].tolist() == [1000, 1200]


def test_profit_outputs_do_not_treat_missing_costs_as_zero():
    backtest = build_backtest_rows()

    assert not backtest.empty
    assert set(backtest["evaluation_type"]) == {"simulated_backtest_not_field_tested"}
    assert set(backtest["cost_data_status"]) == {"uncovered_no_public_download"}
    assert backtest["mean_simulated_net_profit_inr_ha"].isna().all()
    assert backtest["cost_status_by_crop"].str.contains(
        "uncovered_no_public_download"
    ).all()


def test_ablations_reuse_profit_backtest_windows():
    backtest_windows = set(build_backtest_rows()["window_id"])
    ablation_windows = set(build_ablation_rows()["window_id"])

    assert backtest_windows
    assert ablation_windows == backtest_windows


def test_project_forecast_selection_is_only_used_after_its_validation_cutoff():
    assert _latest_selection_target(5) <= pd.Timestamp("2024-05-01")
    assert _latest_selection_target(6) > pd.Timestamp("2024-04-01")
    assert _latest_selection_target(9) <= pd.Timestamp("2025-01-01")
