from __future__ import annotations

import warnings
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.forecasting import forecasting

from ._common import OUTPUT_DIR, load_observed_prices, write_csv


HORIZONS = tuple(range(2, 10))
EVALUATION_TARGET_YEARS = (2024, 2025)
EVALUATION_MONTH = 10
BASE_MODELS = ("Naive", "Seasonal Naive", "SARIMA")
MODELS = ("project_primary", "Naive", "Seasonal Naive", "SARIMA")


def _predict(
    model: str,
    train: pd.Series,
    horizon: int,
    target: pd.Timestamp,
) -> float:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prediction = float(forecasting._predict(model, train, horizon, target))
    convergence_warnings = [
        str(item.message)
        for item in caught
        if "converg" in str(item.message).lower()
    ]
    if convergence_warnings:
        raise RuntimeError("; ".join(convergence_warnings))
    if not np.isfinite(prediction):
        raise ValueError(f"{model} returned a non-finite prediction")
    return prediction


def _load_project_selections() -> dict[tuple[str, str, int], str]:
    metrics_path = Path(forecasting.METRICS)
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing project forecast-selection metrics: {metrics_path}"
        )
    metrics = pd.read_csv(metrics_path)
    required = {"district", "crop", "horizon", "model"}
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(
            f"forecast_metrics.csv missing required columns: {sorted(missing)}"
        )
    metrics["horizon"] = pd.to_numeric(metrics["horizon"], errors="raise").astype(int)
    if metrics.duplicated(["district", "crop", "horizon"]).any():
        raise ValueError("forecast_metrics.csv has duplicate district/crop/horizon rows")
    return {
        (str(row.district), str(row.crop), int(row.horizon)): str(row.model)
        for row in metrics.itertuples(index=False)
    }


def _latest_selection_target(horizon: int) -> pd.Timestamp:
    return max(
        origin + pd.DateOffset(months=horizon)
        for origin in forecasting.VALIDATION_ORIGINS
    )


def _metrics(actual: list[float], predicted: list[float]) -> tuple[float, float]:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    rmse = float(np.sqrt(np.mean((actual_array - predicted_array) ** 2)))
    nonzero = actual_array != 0
    mape = (
        float(np.mean(np.abs((actual_array[nonzero] - predicted_array[nonzero]) / actual_array[nonzero])) * 100)
        if nonzero.any()
        else float("nan")
    )
    return rmse, mape


def _aggregate_rows(
    records: list[dict[str, Any]],
    skipped: list[dict[str, object]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    specifications: list[tuple[str, dict[str, object]]] = [("overall", {})]
    specifications.extend(
        ("horizon", {"horizon": horizon}) for horizon in HORIZONS
    )
    pairs = sorted({(row["district"], row["crop"]) for row in records})
    specifications.extend(
        ("district_crop", {"district": district, "crop": crop})
        for district, crop in pairs
    )
    specifications.extend(
        (
            "district_crop_horizon",
            {"district": district, "crop": crop, "horizon": horizon},
        )
        for district, crop in pairs
        for horizon in HORIZONS
    )

    for model in MODELS:
        model_records = [row for row in records if row["model"] == model]
        for aggregation, dimensions in specifications:
            selected = [
                row
                for row in model_records
                if all(row.get(key) == value for key, value in dimensions.items())
            ]
            actual = [float(row["actual"]) for row in selected]
            predicted = [float(row["predicted"]) for row in selected]
            rmse, mape = _metrics(actual, predicted) if actual else (np.nan, np.nan)
            model_skips = [
                entry
                for entry in skipped
                if entry["model"] == model
                and all(entry.get(key) == value for key, value in dimensions.items())
            ]
            rows.append(
                {
                    "aggregation": aggregation,
                    "district": dimensions.get("district", ""),
                    "crop": dimensions.get("crop", ""),
                    "horizon": dimensions.get("horizon", ""),
                    "model": model,
                    "rmse_inr_per_quintal": rmse,
                    "mape_pct": mape,
                    "n_pairs": len(selected),
                    "skipped_fits": len(model_skips),
                }
            )
    return pd.DataFrame(rows)


def run_benchmark(
    output_path: Path | None = None,
    skipped_path: Path | None = None,
) -> pd.DataFrame:
    prices = load_observed_prices()
    project_selections = _load_project_selections()
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, object]] = []

    for (district, crop), group in prices.groupby(["district", "crop"], sort=True):
        series = (
            group.set_index("month_start")["modal_price"]
            .sort_index()
            .asfreq("MS")
        )
        for horizon in HORIZONS:
            selected_model = project_selections.get(
                (str(district), str(crop), horizon)
            )
            for year in EVALUATION_TARGET_YEARS:
                target = pd.Timestamp(year=year, month=EVALUATION_MONTH, day=1)
                actual = series.get(target)
                if pd.isna(actual):
                    continue
                origin = target - pd.DateOffset(months=horizon)
                train = series.loc[:origin].dropna()
                if len(train) < 24:
                    for model in (*BASE_MODELS, "project_primary"):
                        skipped.append(
                            {
                                "district": district,
                                "crop": crop,
                                "target_month": target.strftime("%Y-%m-%d"),
                                "horizon": horizon,
                                "model": model,
                                "phase": "evaluation",
                                "error_type": "InsufficientHistory",
                                "detail": f"Only {len(train)} observed history rows before cutoff.",
                            }
                        )
                    continue

                predictions: dict[str, float] = {}
                for model in BASE_MODELS:
                    try:
                        predictions[model] = _predict(model, train, horizon, target)
                    except Exception as exc:
                        skipped.append(
                            {
                                "district": district,
                                "crop": crop,
                                "target_month": target.strftime("%Y-%m-%d"),
                                "horizon": horizon,
                                "model": model,
                                "phase": "evaluation",
                                "error_type": type(exc).__name__,
                                "detail": str(exc),
                            }
                        )

                for model, prediction in predictions.items():
                    records.append(
                        {
                            "district": district,
                            "crop": crop,
                            "target_month": target,
                            "horizon": horizon,
                            "model": model,
                            "actual": float(actual),
                            "predicted": prediction,
                        }
                    )
                if selected_model is None or selected_model == "No forecast":
                    skipped.append(
                        {
                            "district": district,
                            "crop": crop,
                            "target_month": target.strftime("%Y-%m-%d"),
                            "horizon": horizon,
                            "model": "project_primary",
                            "phase": "evaluation",
                            "error_type": "NoProjectForecast",
                            "detail": "The project metrics have no selected forecast for this series and horizon.",
                        }
                    )
                    continue

                latest_selection_target = _latest_selection_target(horizon)
                if latest_selection_target > origin:
                    skipped.append(
                        {
                            "district": district,
                            "crop": crop,
                            "target_month": target.strftime("%Y-%m-%d"),
                            "horizon": horizon,
                            "model": "project_primary",
                            "phase": "evaluation",
                            "error_type": "SelectionWouldLeakFuture",
                            "detail": (
                                f"Project selection validation extends to "
                                f"{latest_selection_target:%Y-%m-%d}, after cutoff "
                                f"{origin:%Y-%m-%d}."
                            ),
                        }
                    )
                    continue

                try:
                    if selected_model not in predictions:
                        if selected_model not in {"XGBoost", "LightGBM"} or importlib.util.find_spec(
                            "xgboost" if selected_model == "XGBoost" else "lightgbm"
                        ) is None:
                            raise ImportError(
                                f"Project-selected model {selected_model} is unavailable."
                            )
                        predictions[selected_model] = _predict(
                            selected_model, train, horizon, target
                        )
                    records.append(
                        {
                            "district": district,
                            "crop": crop,
                            "target_month": target,
                            "horizon": horizon,
                            "model": "project_primary",
                            "selected_method": selected_model,
                            "actual": float(actual),
                            "predicted": predictions[selected_model],
                        }
                    )
                except Exception as exc:
                    skipped.append(
                        {
                            "district": district,
                            "crop": crop,
                            "target_month": target.strftime("%Y-%m-%d"),
                            "horizon": horizon,
                            "model": "project_primary",
                            "phase": "evaluation",
                            "error_type": type(exc).__name__,
                            "detail": str(exc),
                        }
                    )

    result = _aggregate_rows(records, skipped)
    result["validation"] = (
        "Walk-forward: 2024-10 and 2025-10 targets; cutoff is target minus horizon; "
        "only observed, non-imputed prices at or before cutoff are training data."
    )
    result["primary_method"] = (
        "The project's saved forecast_metrics.csv model selection, produced by its "
        "walk-forward validation. The selected model is only scored when the latest "
        "project validation target precedes the outer cutoff."
    )
    result["imputed_months_excluded"] = True
    write_csv(result, output_path or OUTPUT_DIR / "forecast_benchmark.csv")
    write_csv(
        pd.DataFrame(
            skipped,
            columns=[
                "district",
                "crop",
                "target_month",
                "horizon",
                "model",
                "phase",
                "error_type",
                "detail",
            ],
        ),
        skipped_path or OUTPUT_DIR / "forecast_skipped_series.csv",
    )
    return result


def main() -> None:
    result = run_benchmark()
    overall = result[result["aggregation"] == "overall"]
    print(overall[["model", "rmse_inr_per_quintal", "mape_pct", "n_pairs", "skipped_fits"]].to_string(index=False))


if __name__ == "__main__":
    main()

