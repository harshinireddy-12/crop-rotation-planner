from datetime import date
from pathlib import Path
import importlib
import sys
from types import ModuleType

import pandas as pd
import pytest

from src.forecasting import forecast_price
from src.suitability import evaluate_candidates


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERVAL_COLUMNS = ["forecast", "lower_80", "upper_80", "lower_95", "upper_95"]


def test_processed_prices_and_forecasts_are_nonnegative_and_intervals_ordered() -> None:
    prices = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "prices_monthly.csv")
    assert (prices["modal_price"] >= 0).all()

    forecasts = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "price_forecasts.csv")
    for column in INTERVAL_COLUMNS:
        values = forecasts[column].dropna()
        assert (values >= 0).all()

    complete = forecasts.dropna(subset=INTERVAL_COLUMNS)
    assert all(
        row["lower_95"] <= row["lower_80"] <= row["forecast"]
        <= row["upper_80"] <= row["upper_95"]
        for _, row in complete.iterrows()
    )


def test_live_forecast_values_are_nonnegative_and_intervals_ordered() -> None:
    result = forecast_price("Nizamabad", "Chickpea", date(2026, 1, 1))
    values = [
        result.get("forecast"),
        result.get("lower_80"),
        result.get("upper_80"),
        result.get("lower_95"),
        result.get("upper_95"),
    ]
    assert all(value is None or value >= 0 for value in values)

    if result.get("forecast") is not None:
        assert result["lower_95"] <= result["lower_80"] <= result["forecast"]
        assert result["forecast"] <= result["upper_80"] <= result["upper_95"]


def test_rejected_crop_has_nonempty_reason_codes() -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    frame = evaluate_candidates(
        "Karimnagar",
        "Rabi",
        ["Cotton"],
        "Paddy",
        processed_dir,
    )
    rejected = frame.loc[frame["status"] == "ineligible"]
    assert not rejected.empty
    assert all(rejected["reason_codes"].map(bool))


def test_unknown_forecast_inputs_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="Unknown district"):
        forecast_price("Unknown district", "Chickpea", date(2026, 1, 1))
    with pytest.raises(ValueError, match="Unknown crop"):
        forecast_price("Nizamabad", "Unknown crop", date(2026, 1, 1))


def test_app_services_handle_missing_optimizer(monkeypatch) -> None:
    xai_stub = ModuleType("src.xai")
    xai_stub.explain_yield_rows = lambda *args, **kwargs: []
    xai_stub.generate_leg_explanation = lambda *args, **kwargs: {}
    xai_stub.generate_plan_summary = lambda *args, **kwargs: {}
    xai_stub.normalize_leg_signals = lambda *args, **kwargs: {}
    xai_stub.normalize_price_band = lambda *args, **kwargs: {
        "price_source_status": "unavailable",
        "flags": ["PRICE_BAND_UNAVAILABLE"],
    }
    monkeypatch.setitem(sys.modules, "src.xai", xai_stub)
    sys.modules.pop("app.services", None)
    services = importlib.import_module("app.services")

    unavailable = services.run_optimization(
        "Warangal",
        "Kharif",
        num_seasons=3,
        prev_crop="Paddy",
        constraints={"N": 100},
    )
    assert unavailable["status"] == "optimizer_unavailable"
    assert unavailable["plans"] == []
    assert "not merged" in unavailable["error"]
    assert unavailable["request"]["constraints"] == {"N": 100}

    pipeline = services.run_full_pipeline(
        "Unknown district",
        "Kharif",
        num_seasons=2,
    )
    assert pipeline["status"] == "ready"
    assert pipeline["optimization"]["status"] == "optimizer_unavailable"
    assert pipeline["plans"] == []
