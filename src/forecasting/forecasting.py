from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import SEED


ROOT = Path(__file__).resolve().parents[2]
PRICES = ROOT / "data" / "processed" / "prices_monthly.csv"
RULES = ROOT / "data" / "processed" / "rotation_rules.csv"
METRICS = ROOT / "data" / "processed" / "forecast_metrics.csv"
FORECASTS = ROOT / "data" / "processed" / "price_forecasts.csv"
MODEL_HORIZON_METRICS = ROOT / "data" / "processed" / "model_horizon_metrics.csv"
DATA_END = pd.Timestamp("2025-10-01")
HORIZONS = range(2, 10)
MODELS = ("Naive", "Seasonal Naive", "SARIMA", "Prophet", "XGBoost", "LightGBM")
VALIDATION_ORIGINS = (pd.Timestamp("2023-03-01"), pd.Timestamp("2023-07-01"), pd.Timestamp("2023-11-01"))
MIN_SERIES_RESIDUALS = 20


def _load() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not PRICES.exists():
        raise FileNotFoundError(f"Missing processed price CSV: {PRICES}")
    prices = pd.read_csv(PRICES)
    required = {"district", "crop", "month_start", "modal_price"}
    if set(prices.columns) != required:
        raise ValueError(f"Expected columns {sorted(required)}, got {list(prices.columns)}")
    prices["month_start"] = pd.to_datetime(prices["month_start"], errors="raise")
    prices["modal_price"] = pd.to_numeric(prices["modal_price"], errors="raise")
    rules = pd.read_csv(RULES)
    return prices, rules


def _series(prices: pd.DataFrame, district: str, crop: str) -> pd.Series:
    rows = prices[(prices["district"] == district) & (prices["crop"] == crop)]
    if rows.empty:
        raise ValueError(f"Unknown district/crop series: {district}/{crop}")
    return rows.set_index("month_start")["modal_price"].sort_index().asfreq("MS")


def _continuous_segment(series: pd.Series, end: pd.Timestamp) -> pd.Series:
    observed = series.dropna()
    observed = observed[observed.index <= end]
    if observed.empty:
        return observed
    start = observed.index[-1]
    while start > observed.index[0] and pd.Timestamp(start - pd.offsets.MonthBegin(1)) in observed.index:
        start = start - pd.offsets.MonthBegin(1)
    return observed.loc[start:end]


def _eligibility(series: pd.Series) -> tuple[bool, bool, str]:
    observed = series.dropna()
    last = observed.index[-1] if not observed.empty else pd.NaT
    if observed.empty or len(observed) < 12:
        return False, True, "too_sparse"
    if pd.isna(last) or last < DATA_END - pd.DateOffset(months=24):
        return False, True, "too_old"
    recent = _continuous_segment(series, last)
    if len(recent) < 24:
        return False, False, "baseline_recent_history_short"
    return True, False, "model_eligible"


def _naive(train: pd.Series, h: int) -> float:
    return float(train.dropna().iloc[-1])


def _seasonal(train: pd.Series, h: int, target: pd.Timestamp) -> float:
    values = train.dropna().asfreq("MS")
    origin = target - pd.DateOffset(months=h)
    candidate = target - pd.DateOffset(months=12)
    while candidate > origin:
        candidate -= pd.DateOffset(months=12)
    if candidate not in values.index or pd.isna(values.loc[candidate]):
        raise ValueError(f"Missing seasonal month: {candidate.strftime('%Y-%m-01')}")
    return float(values.loc[candidate])


def _sarima(train: pd.Series, h: int, target: pd.Timestamp) -> float:
    values = train.dropna().asfreq("MS")
    order = (1, 1, 1)
    seasonal = (1, 1, 0, 12) if len(values) >= 36 else (0, 0, 0, 0)
    model = SARIMAX(values, order=order, seasonal_order=seasonal,
                    enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False, maxiter=80)
    steps = (target.year - values.index[-1].year) * 12 + target.month - values.index[-1].month
    return float(fit.forecast(steps).iloc[-1])


def _prophet(train: pd.Series, h: int, target: pd.Timestamp) -> float:
    from prophet import Prophet
    if not _prophet_runtime_available():
        raise RuntimeError("Prophet runtime blocked by Windows Application Control")
    np.random.seed(SEED)
    values = train.dropna().reset_index()
    values.columns = ["ds", "y"]
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                    daily_seasonality=False)
    model.fit(values)
    last = values["ds"].max()
    steps = (target.year - last.year) * 12 + target.month - last.month
    future = model.make_future_dataframe(periods=steps, freq="MS")
    return float(model.predict(future)["yhat"].iloc[-1])


@lru_cache(maxsize=1)
def _prophet_runtime_available() -> bool:
    bin_path = (Path(__file__).resolve().parents[2] / ".venv" / "Lib" / "site-packages"
                / "prophet" / "stan_model" / "prophet_model.bin")
    if not bin_path.exists():
        return False
    try:
        result = subprocess.run([str(bin_path), "info"], capture_output=True,
                                timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _tree_features(series: pd.Series, target: pd.Timestamp, h: int) -> np.ndarray:
    values = series.dropna()
    target_month = target.month
    lags = [values.loc[values.index <= target - pd.DateOffset(months=k)].iloc[-1]
            for k in (h, h + 1, h + 2, h + 12)]
    past = values.loc[values.index < target]
    roll = past.tail(3).mean() if len(past) >= 3 else past.mean()
    roll12 = past.tail(12).mean() if len(past) >= 12 else past.mean()
    return np.array(lags + [roll, roll12, target_month, np.sin(2*np.pi*target_month/12),
                            np.cos(2*np.pi*target_month/12)], dtype=float)


def _tree(train: pd.Series, h: int, target: pd.Timestamp, kind: str) -> float:
    values = train.dropna()
    rows, y = [], []
    for idx in range(24, len(values)):
        t = values.index[idx]
        if t <= values.index[0] + pd.DateOffset(months=24):
            continue
        rows.append(_tree_features(values.iloc[:idx], t, h))
        y.append(float(values.iloc[idx]))
    if len(rows) < 12:
        return _seasonal(train, h, target)
    if kind == "XGBoost":
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=150, max_depth=3, learning_rate=.05,
                             random_state=SEED, n_jobs=1, verbosity=0)
    else:
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=150, max_depth=3, learning_rate=.05,
                              random_state=SEED, n_jobs=1, verbosity=-1)
    model.fit(np.asarray(rows), np.asarray(y))
    return float(model.predict(_tree_features(values, target, h).reshape(1, -1))[0])


def _predict(name: str, train: pd.Series, h: int, target: pd.Timestamp) -> float:
    if name == "Naive":
        return _naive(train, h)
    if name == "Seasonal Naive":
        return _seasonal(train, h, target)
    if name == "SARIMA":
        return _sarima(train, h, target)
    if name == "Prophet":
        return _prophet(train, h, target)
    return _tree(train, h, target, name)


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    mape = np.mean(np.abs((actual - predicted) / np.where(actual == 0, np.nan, actual))) * 100
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape": float(mape),
    }


def _validation(series: pd.Series, h: int, model: str) -> tuple[list[float], list[float]]:
    records = _validation_records(series, h, model)
    return ([r[1] for r in records], [r[2] for r in records])


def _validation_records(series: pd.Series, h: int, model: str) -> list[tuple[pd.Timestamp, float, float]]:
    records = []
    for origin in VALIDATION_ORIGINS:
        target = origin + pd.DateOffset(months=h)
        train = series.loc[:origin].dropna()
        if len(train) < 24 or target > DATA_END:
            continue
        actual_value = series.get(target)
        if pd.isna(actual_value):
            continue
        try:
            pred = _predict(model, train, h, target)
        except Exception:
            continue
        records.append((origin, float(actual_value), float(pred)))
    return records


def _holdout_pairs(series: pd.Series, h: int, model: str) -> tuple[list[float], list[float]]:
    actual, predicted = [], []
    for target in pd.date_range("2024-11-01", "2025-10-01", freq="MS"):
        origin = target - pd.DateOffset(months=h)
        train = series.loc[:origin].dropna()
        actual_value = series.get(target)
        if pd.isna(actual_value) or len(train) < 24:
            continue
        try:
            predicted.append(_predict(model, train, h, target))
            actual.append(float(actual_value))
        except Exception:
            continue
    if not actual:
        return [], []
    return actual, predicted


def _holdout_mape(series: pd.Series, h: int, model: str) -> float:
    actual, predicted = _holdout_pairs(series, h, model)
    return _metrics(actual, predicted)["mape"] if actual else np.nan


def _forecast_target(series: pd.Series, h: int) -> pd.Timestamp:
    last_observed = series.dropna().index[-1]
    return last_observed + pd.DateOffset(months=h)


def _series_is_stale(series: pd.Series) -> bool:
    last_observed = series.dropna().index[-1]
    return last_observed < DATA_END - pd.DateOffset(months=6)


def _relative_residuals(actual: list[float], residuals: list[float]) -> list[float]:
    actual_array = np.asarray(actual, dtype=float)
    residual_array = np.asarray(residuals, dtype=float)
    return np.divide(residual_array, actual_array,
                     out=np.full_like(residual_array, np.nan),
                     where=actual_array != 0).tolist()


@lru_cache(maxsize=8)
def _pooled_relative_errors(h: int) -> list[float]:
    prices, _ = _load()
    pooled = []
    for (_, _), group in prices.groupby(["district", "crop"]):
        series = group.set_index("month_start")["modal_price"].sort_index().asfreq("MS")
        model, _, residuals, actual = _select(series, h)
        if model != "No forecast":
            pooled.extend(r for r in _relative_residuals(actual, residuals)
                          if np.isfinite(r))
    return pooled


def _interval_bounds(forecast: float | np.ndarray, relative_errors: list[float],
                     level: int) -> tuple[float | np.ndarray, float | np.ndarray]:
    q_low, q_high = (.1, .9) if level == 80 else (.025, .975)
    errors = np.asarray(relative_errors, dtype=float)
    errors = errors[np.isfinite(errors)]
    if not len(errors):
        return np.nan, np.nan
    low_error, high_error = np.quantile(errors, [q_low, q_high])
    forecast_array = np.asarray(forecast, dtype=float)
    lower = np.maximum(0, forecast_array / (1 - low_error))
    upper = forecast_array / (1 - high_error)
    return lower, upper


def _coverage(actual: list[float], predicted: list[float],
              relative_errors: list[float], level: int) -> float:
    if not actual or not relative_errors:
        return np.nan
    lower, upper = _interval_bounds(np.asarray(predicted), relative_errors, level)
    return float(np.mean((np.asarray(actual) >= lower) & (np.asarray(actual) <= upper)))


def _model_horizon_report(records_by_horizon: dict[int, dict[str, dict]]) -> pd.DataFrame:
    available_models = ("Naive", "Seasonal Naive", "SARIMA", "XGBoost", "LightGBM")
    rows = []
    for h in HORIZONS:
        records_by_model = records_by_horizon[h]
        common_keys = set.intersection(*(set(records) for records in records_by_model.values()))
        common = []
        for key in sorted(common_keys):
            actual = records_by_model["Seasonal Naive"][key][0]
            common.append((actual, {model: records_by_model[model][key][1]
                                    for model in available_models}))
        for model in MODELS:
            if model == "Prophet":
                rows.append({"horizon": h, "model": model, "availability": "unavailable",
                             "mae": np.nan, "rmse": np.nan, "mape": np.nan,
                             "improvement_over_seasonal_naive": np.nan,
                             "n_pairs": 0, "n_series": 0, "n_folds": 0})
                continue
            if not common:
                metrics = {"mae": np.nan, "rmse": np.nan, "mape": np.nan}
            else:
                actual = np.asarray([r[0] for r in common])
                predicted = np.asarray([r[1][model] for r in common])
                metrics = _metrics(actual, predicted)
            seasonal_mape = _metrics(
                np.asarray([r[0] for r in common]),
                np.asarray([r[1]["Seasonal Naive"] for r in common])
            )["mape"] if common else np.nan
            improvement = ((seasonal_mape - metrics["mape"]) / seasonal_mape * 100
                           if np.isfinite(seasonal_mape) and seasonal_mape else np.nan)
            rows.append({"horizon": h, "model": model, "availability": "available",
                         **metrics, "improvement_over_seasonal_naive": improvement,
                         "n_pairs": len(common),
                         "n_series": len({key[0:2] for key in common_keys}),
                         "n_folds": len({key[2] for key in common_keys})})
    return pd.DataFrame(rows)


def _select_with_records(series: pd.Series, h: int) -> tuple[
        str, dict[str, float], list[float], list[float], dict[str, list[tuple[pd.Timestamp, float, float]]]]:
    eligible, no_forecast, reason = _eligibility(series)
    if no_forecast:
        return "No forecast", {"mae": np.nan, "rmse": np.nan, "mape": np.nan}, [], [], {}
    candidates = ("Naive", "Seasonal Naive")
    if eligible:
        candidates += ("SARIMA", "Prophet", "XGBoost", "LightGBM")
    best_name, best_metrics, best_resid = "Naive", None, []
    best_actual, best_pred = [], []
    records_by_model = {}
    for name in candidates:
        records = _validation_records(series, h, name)
        records_by_model[name] = records
        actual, pred = ([r[1] for r in records], [r[2] for r in records])
        if len(actual) < 2:
            continue
        metrics = _metrics(actual, pred)
        if best_metrics is None or metrics["mae"] < best_metrics["mae"]:
            best_name, best_metrics = name, metrics
            best_actual, best_pred = actual, pred
    if best_metrics is None:
        return "No forecast", {"mae": np.nan, "rmse": np.nan, "mape": np.nan}, [], [], records_by_model
    residuals = np.asarray(best_actual) - np.asarray(best_pred)
    return best_name, best_metrics, residuals.tolist(), best_actual, records_by_model


def _select(series: pd.Series, h: int) -> tuple[str, dict[str, float], list[float], list[float]]:
    selected, metrics, residuals, actual, _ = _select_with_records(series, h)
    return selected, metrics, residuals, actual


def build_outputs() -> None:
    prices, _ = _load()
    selections = []
    for (district, crop), group in prices.groupby(["district", "crop"]):
        series = group.set_index("month_start")["modal_price"].sort_index().asfreq("MS")
        last_observed = series.dropna().index[-1]
        stale = _series_is_stale(series)
        for h in HORIZONS:
            target = _forecast_target(series, h)
            if stale:
                model, metrics, residuals, actual, records = (
                    "No forecast", {"mae": np.nan, "rmse": np.nan, "mape": np.nan},
                    [], [], {})
            else:
                model, metrics, residuals, actual, records = _select_with_records(series, h)
            fallback = model in ("Naive", "Seasonal Naive")
            holdout_actual, holdout_pred = (_holdout_pairs(series, h, model)
                                            if model != "No forecast" else ([], []))
            holdout_mape = _metrics(holdout_actual, holdout_pred)["mape"] if holdout_actual else np.nan
            seasonal_actual, seasonal_pred = _validation(series, h, "Seasonal Naive")
            seasonal_mape = _metrics(seasonal_actual, seasonal_pred)["mape"] if seasonal_actual else np.nan
            improvement = ((seasonal_mape - metrics["mape"]) / seasonal_mape * 100
                           if np.isfinite(seasonal_mape) and seasonal_mape else np.nan)
            relative = _relative_residuals(actual, residuals)
            selections.append({"district": district, "crop": crop, "horizon": h,
                               "model": model, "fallback": fallback, "metrics": metrics,
                               "residuals": residuals, "actual": actual,
                               "relative": relative, "holdout_actual": holdout_actual,
                               "holdout_pred": holdout_pred,
                               "holdout_mape": holdout_mape,
                               "improvement": improvement, "records": records,
                               "last_observed_month": last_observed,
                               "target_month": target})
    available_models = ("Naive", "Seasonal Naive", "SARIMA", "XGBoost", "LightGBM")
    records_by_horizon = {h: {model: {} for model in available_models}
                          for h in HORIZONS}
    for row in selections:
        h = row["horizon"]
        key_prefix = (row["district"], row["crop"])
        for model, records in row["records"].items():
            if model in available_models:
                for origin, actual, pred in records:
                    records_by_horizon[h][model][key_prefix + (origin,)] = (actual, pred)
    pooled = {}
    for h in HORIZONS:
        pooled[h] = [r for row in selections if row["horizon"] == h
                     for r in row["relative"] if np.isfinite(r)]
    metric_rows, forecast_rows = [], []
    for row in selections:
        district, crop, h = row["district"], row["crop"], row["horizon"]
        model, metrics = row["model"], row["metrics"]
        metric_rows.append({"district": district, "crop": crop, "horizon": h,
                            "model": model, "fallback": row["fallback"], **metrics,
                            "holdout_mape": row["holdout_mape"],
                            "improvement_over_seasonal_naive": row["improvement"]})
        series = prices[(prices["district"] == district) & (prices["crop"] == crop)]
        series = series.set_index("month_start")["modal_price"].sort_index().asfreq("MS")
        target = row["target_month"]
        if model == "No forecast":
            forecast = np.nan
        else:
            origin = target - pd.DateOffset(months=h)
            train = series.loc[:origin].dropna()
            try:
                forecast = _predict(model, train, h, target)
            except ValueError as exc:
                if "Missing seasonal month" not in str(exc):
                    raise
                model = "No forecast"
                forecast = np.nan
        relative_errors = row["relative"] if len(row["relative"]) >= MIN_SERIES_RESIDUALS else pooled[h]
        if relative_errors and model != "No forecast":
            lower80, upper80 = _interval_bounds(forecast, relative_errors, 80)
            lower95, upper95 = _interval_bounds(forecast, relative_errors, 95)
            coverage80 = _coverage(row["holdout_actual"], row["holdout_pred"], relative_errors, 80)
            coverage95 = _coverage(row["holdout_actual"], row["holdout_pred"], relative_errors, 95)
        else:
            lower80 = upper80 = lower95 = upper95 = np.nan
            coverage80 = coverage95 = np.nan
        forecast_rows.append({"district": district, "crop": crop, "horizon": h,
                              "target_month": target.strftime("%Y-%m-01"),
                              "forecast": forecast, "lower_80": lower80,
                              "upper_80": upper80, "lower_95": lower95,
                              "upper_95": upper95, "coverage_80": coverage80,
                              "coverage_95": coverage95, "model_used": model,
                              "is_fallback": row["fallback"] if model != "No forecast" else False,
                              "data_end_date": DATA_END.strftime("%Y-%m-01"),
                              "last_observed_month": row["last_observed_month"].strftime("%Y-%m-01")})
    pd.DataFrame(metric_rows).to_csv(METRICS, index=False)
    pd.DataFrame(forecast_rows).to_csv(FORECASTS, index=False)
    _model_horizon_report(records_by_horizon).to_csv(MODEL_HORIZON_METRICS, index=False)
    print(f"Wrote {METRICS}, {FORECASTS}, and {MODEL_HORIZON_METRICS}")


def forecast_price(district: str, crop: str, sowing_date: date | str) -> dict[str, Any]:
    prices, rules = _load()
    if district not in set(prices["district"]):
        raise ValueError(f"Unknown district: {district}")
    if crop not in set(rules["crop"]):
        raise ValueError(f"Unknown crop: {crop}")
    if crop not in set(prices["crop"]):
        raise ValueError(f"No price series for crop: {crop}")
    sowing = pd.Timestamp(sowing_date)
    duration = int(rules.loc[rules["crop"] == crop, "duration_days"].iloc[0])
    harvest = sowing + pd.Timedelta(days=duration)
    harvest_month = harvest.to_period("M").to_timestamp()
    series = _series(prices, district, crop)
    last_observed = series.dropna().index[-1]
    horizon = (harvest_month.year - last_observed.year) * 12 + harvest_month.month - last_observed.month
    eligible, no_forecast, reason = _eligibility(series)
    if no_forecast:
        return {"harvest_month": harvest_month.strftime("%Y-%m-01"), "forecast": None,
                "lower_80": None, "upper_80": None, "lower_95": None, "upper_95": None,
                "volatility": None, "model_used": "No forecast", "holdout_mape": None,
                "validation_mape": None,
                "is_fallback": True, "data_end_date": DATA_END.strftime("%Y-%m-01"),
                "horizon_from_last_observed": horizon, "reason": reason}
    if horizon < 2 or horizon > 9:
        return {"harvest_month": harvest_month.strftime("%Y-%m-01"), "forecast": None,
                "lower_80": None, "upper_80": None, "lower_95": None, "upper_95": None,
                "volatility": None, "model_used": "No forecast", "holdout_mape": None,
                "validation_mape": None,
                "is_fallback": True, "data_end_date": DATA_END.strftime("%Y-%m-01"),
                "horizon_from_last_observed": horizon,
                "reason": "horizon_outside_2_to_9"}
    model, metrics, residuals, validation_actual = _select(series, horizon)
    if model == "No forecast":
        return {"harvest_month": harvest_month.strftime("%Y-%m-01"), "forecast": None,
                "lower_80": None, "upper_80": None, "lower_95": None, "upper_95": None,
                "volatility": None, "model_used": "No forecast", "holdout_mape": None,
                "validation_mape": None,
                "is_fallback": True, "data_end_date": DATA_END.strftime("%Y-%m-01"),
                "horizon_from_last_observed": horizon, "reason": "validation_insufficient"}
    origin = harvest_month - pd.DateOffset(months=horizon)
    train = series.loc[:origin].dropna()
    forecast = _predict(model, train, horizon, harvest_month)
    relative = np.asarray(_relative_residuals(validation_actual, residuals))
    volatility = float(np.nanstd(relative)) if len(relative) else np.nan
    relative_errors = relative.tolist() if len(relative) >= MIN_SERIES_RESIDUALS else _pooled_relative_errors(horizon)
    lower80, upper80 = _interval_bounds(forecast, relative_errors, 80) if relative_errors else (np.nan, np.nan)
    lower95, upper95 = _interval_bounds(forecast, relative_errors, 95) if relative_errors else (np.nan, np.nan)
    holdout_mape = _holdout_mape(series, horizon, model)
    return {"harvest_month": harvest_month.strftime("%Y-%m-01"), "forecast": float(forecast),
            "lower_80": float(lower80), "upper_80": float(upper80),
            "lower_95": float(lower95), "upper_95": float(upper95),
            "volatility": volatility, "model_used": model,
            "holdout_mape": holdout_mape, "validation_mape": metrics["mape"],
            "is_fallback": model in ("Naive", "Seasonal Naive"),
            "data_end_date": DATA_END.strftime("%Y-%m-01"),
            "horizon_from_last_observed": horizon, "reason": "ok"}


if __name__ == "__main__":
    build_outputs()
