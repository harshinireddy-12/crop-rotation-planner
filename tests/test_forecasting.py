from datetime import date
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import numpy as np

from src.forecasting import forecast_price
import src.forecasting.forecasting as forecasting
from src.forecasting.forecasting import (_continuous_segment, _coverage,
                                         _eligibility, _forecast_target,
                                         _interval_bounds, _sarima, _seasonal,
                                         _series_is_stale)


def test_harvest_month_uses_duration_days():
    result = forecast_price("Nizamabad", "Chickpea", date(2026, 1, 1))
    assert result["harvest_month"] == "2026-04-01"


def test_invalid_district_and_crop_raise_clear_errors():
    with pytest.raises(ValueError, match="Unknown district"):
        forecast_price("Not a district", "Chickpea", date(2026, 1, 1))
    with pytest.raises(ValueError, match="Unknown crop"):
        forecast_price("Nizamabad", "Not a crop", date(2026, 1, 1))


def test_interval_bounds_are_ordered_and_nonnegative():
    result = forecast_price("Nizamabad", "Chickpea", date(2026, 1, 1))
    if result["forecast"] is not None:
        assert result["lower_95"] <= result["lower_80"] <= result["upper_80"] <= result["upper_95"]
        assert result["lower_95"] >= 0
        assert result["lower_80"] >= 0


def test_long_gap_is_not_filled():
    index = pd.date_range("2020-01-01", periods=36, freq="MS")
    series = pd.Series(range(36), index=index, dtype=float)
    series.loc["2021-01":"2022-12"] = float("nan")
    segment = _continuous_segment(series, pd.Timestamp("2022-12-01"))
    assert len(segment) == 12
    assert segment.index.min() == pd.Timestamp("2020-01-01")


def test_too_sparse_or_too_old_returns_no_forecast():
    sparse = pd.Series([1.0, 2.0], index=pd.date_range("2025-09-01", periods=2, freq="MS"))
    eligible, no_forecast, reason = _eligibility(sparse)
    assert not eligible
    assert no_forecast
    assert reason == "too_sparse"


def test_interval_bounds_and_coverage_with_known_relative_errors():
    relative_errors = [-0.2, 0.0, 0.2]
    lower80, upper80 = _interval_bounds(100.0, relative_errors, 80)
    lower95, upper95 = _interval_bounds(100.0, relative_errors, 95)
    assert lower80 == pytest.approx(86.20689655172414)
    assert upper80 == pytest.approx(119.04761904761905)
    assert lower95 == pytest.approx(84.03361344537815)
    assert upper95 == pytest.approx(123.4567901234568)
    actual = [90.0, 120.0, 100.0]
    predicted = [100.0, 100.0, 100.0]
    assert _coverage(actual, predicted, relative_errors, 80) == pytest.approx(2 / 3)
    assert _coverage(actual, predicted, relative_errors, 95) == pytest.approx(1.0)


def test_seasonal_uses_observed_target_month_minus_12():
    index = pd.date_range("2020-01-01", periods=60, freq="MS")
    train = pd.Series(np.arange(60, dtype=float), index=index)
    target = pd.Timestamp("2026-01-01")
    assert _seasonal(train, 14, target) == pytest.approx(48.0)

    missing = train.copy()
    missing.loc["2024-01-01"] = float("nan")
    with pytest.raises(ValueError, match="Missing seasonal month"):
        _seasonal(missing, 14, target)


def test_sarima_and_prophet_step_to_target_when_train_ends_before_origin(monkeypatch):
    train = pd.Series(np.arange(33, dtype=float),
                      index=pd.date_range("2022-01-01", periods=33, freq="MS"))
    target = pd.Timestamp("2025-01-01")
    captured = {}

    class FakeFit:
        def forecast(self, steps):
            captured["sarima_steps"] = steps
            return pd.Series([999.0])

    class FakeSARIMAX:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, *args, **kwargs):
            return FakeFit()

    monkeypatch.setattr(forecasting, "SARIMAX", FakeSARIMAX)
    assert _sarima(train, 2, target) == 999.0
    assert captured["sarima_steps"] == 4

    class FakeProphet:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, values):
            pass

        def make_future_dataframe(self, periods, freq):
            captured["prophet_steps"] = periods
            return pd.DataFrame({"ds": pd.date_range("2022-01-01", periods=periods, freq=freq)})

        def predict(self, future):
            return pd.DataFrame({"yhat": np.arange(len(future), dtype=float)})

    monkeypatch.setattr(forecasting, "_prophet_runtime_available", lambda: True)
    monkeypatch.setitem(sys.modules, "prophet", SimpleNamespace(Prophet=FakeProphet))
    assert forecasting._prophet(train, 2, target) == pytest.approx(3.0)
    assert captured["prophet_steps"] == 4


def test_build_target_uses_series_last_observed_and_stale_rule():
    series = pd.Series([1.0], index=pd.DatetimeIndex(["2024-10-01"]))
    assert _forecast_target(series, 2) == pd.Timestamp("2024-12-01")
    assert _series_is_stale(series)
    fresh = pd.Series([1.0], index=pd.DatetimeIndex(["2025-04-01"]))
    assert not _series_is_stale(fresh)


def test_forecast_price_returns_real_holdout_and_validation_mape(monkeypatch):
    monkeypatch.setattr(forecasting, "_select",
                        lambda series, h: ("Naive", {"mae": 1.0, "rmse": 2.0, "mape": 7.5},
                                           [10.0, -10.0], [100.0, 90.0]))
    monkeypatch.setattr(forecasting, "_holdout_mape", lambda series, h, model: 12.3)
    monkeypatch.setattr(forecasting, "_predict", lambda name, train, h, target: 100.0)
    monkeypatch.setattr(forecasting, "_pooled_relative_errors", lambda h: [0.1])
    monkeypatch.setattr(forecasting, "_eligibility",
                        lambda series: (True, False, "model_eligible"))
    fresh = pd.Series(np.arange(36, dtype=float),
                      index=pd.date_range("2023-01-01", periods=36, freq="MS"))
    monkeypatch.setattr(forecasting, "_series", lambda prices, district, crop: fresh)
    result = forecast_price("Nizamabad", "Chickpea", date(2026, 1, 1))
    assert result["holdout_mape"] == pytest.approx(12.3)
    assert result["validation_mape"] == pytest.approx(7.5)

