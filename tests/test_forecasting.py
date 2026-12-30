from datetime import date

import pandas as pd
import pytest

from src.forecasting import forecast_price
from src.forecasting.forecasting import (_continuous_segment, _coverage,
                                         _eligibility, _interval_bounds)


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
    assert lower80 == pytest.approx(100 / (1 + 0.16))
    assert upper80 == pytest.approx(100 / (1 - 0.16))
    assert lower95 == pytest.approx(100 / (1 + 0.19))
    assert upper95 == pytest.approx(100 / (1 - 0.19))
    actual = [90.0, 120.0, 100.0]
    predicted = [100.0, 100.0, 100.0]
    assert _coverage(actual, predicted, relative_errors, 80) == pytest.approx(2 / 3)
    assert _coverage(actual, predicted, relative_errors, 95) == pytest.approx(1.0)

