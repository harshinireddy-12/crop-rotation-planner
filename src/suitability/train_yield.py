from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TARGET_COLUMN = "yield_qtl_per_acre"
YEAR_COLUMN = "year"
FEATURE_COLUMNS = [
    "district",
    "crop",
    "season",
    "year_index",
    "area_ha",
    "source_districts",
]
CATEGORICAL_COLUMNS = ["district", "crop", "season"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "district",
        "crop",
        "season",
        "year",
        "area_ha",
        "source_districts",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Yield data missing required feature columns: {sorted(missing)}")

    features = pd.DataFrame(index=df.index)
    features["district"] = df["district"]
    features["crop"] = df["crop"]
    features["season"] = df["season"]
    features["year_index"] = pd.to_numeric(
        df["year"].astype(str).str.extract(r"^(\d{4})", expand=False),
        errors="coerce",
    )
    features["area_ha"] = pd.to_numeric(df["area_ha"], errors="coerce")
    features["source_districts"] = pd.to_numeric(
        df["source_districts"], errors="coerce"
    )

    for column in CATEGORICAL_COLUMNS:
        features[column] = features[column].astype("category")
    return features


def _year_start(value: object) -> float:
    match = pd.Series([value], dtype="object").astype(str).str.extract(
        r"^(\d{4})", expand=False
    )
    return float(match.iloc[0]) if match.iloc[0] is not None else float("nan")


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_yield_models(
    input_path: Path,
    models_dir: Path,
) -> dict[str, object]:
    df = pd.read_csv(input_path)
    required = set(FEATURE_COLUMNS) - {"year_index"} | {
        YEAR_COLUMN,
        TARGET_COLUMN,
    }
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Yield data missing required columns: {sorted(missing_columns)}")

    raw_row_count = len(df)
    target_missing_count = int(df[TARGET_COLUMN].isna().sum())
    usable = df[df[TARGET_COLUMN].notna()].copy()
    usable["_year_start"] = usable[YEAR_COLUMN].map(_year_start)
    if usable["_year_start"].isna().any():
        raise ValueError("Rows with non-null target contain invalid year labels")

    unique_years = sorted(usable["_year_start"].unique())
    if len(unique_years) < 2:
        raise ValueError("At least two distinct years are required for temporal split")
    test_year_count = max(1, int(np.ceil(len(unique_years) * 0.25)))
    train_years = unique_years[:-test_year_count]
    test_years = unique_years[-test_year_count:]
    train_mask = usable["_year_start"].isin(train_years)
    test_mask = usable["_year_start"].isin(test_years)

    train_df = usable.loc[train_mask].copy()
    test_df = usable.loc[test_mask].copy()
    train_features = build_features(train_df)
    test_features = build_features(test_df)

    train_target = train_df[TARGET_COLUMN].astype(float)
    test_target = test_df[TARGET_COLUMN].astype(float)

    baseline_by_group = (
        train_df.assign(_target=train_target)
        .groupby(["district", "crop", "season"], observed=True)["_target"]
        .mean()
    )
    test_group_keys = test_df.set_index(["district", "crop", "season"]).index
    baseline_pred = test_group_keys.map(baseline_by_group)
    baseline_valid = ~pd.isna(baseline_pred)

    model = LGBMRegressor(
        objective="regression",
        random_state=42,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(train_features, train_target)
    lgbm_pred = model.predict(test_features)

    comparable_mask = np.asarray(baseline_valid)
    baseline_metrics = _metrics(
        test_target.iloc[comparable_mask],
        np.asarray(baseline_pred)[comparable_mask].astype(float),
    )
    lgbm_metrics = _metrics(
        test_target.iloc[comparable_mask],
        np.asarray(lgbm_pred)[comparable_mask],
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "yield_lgbm.joblib")

    feature_metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target_column": TARGET_COLUMN,
        "split_column": YEAR_COLUMN,
        "split_year_column": "_year_start",
    }
    (models_dir / "yield_features.json").write_text(
        json.dumps(feature_metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    metrics = {
        "split": {
            "method": "strict_temporal",
            "train_years": [str(int(year)) for year in train_years],
            "test_years": [str(int(year)) for year in test_years],
            "train_start": str(int(train_years[0])) + "-" + str(int(train_years[0]) + 1),
            "train_end": str(int(train_years[-1])) + "-" + str(int(train_years[-1]) + 1),
            "test_start": str(int(test_years[0])) + "-" + str(int(test_years[0]) + 1),
            "test_end": str(int(test_years[-1])) + "-" + str(int(test_years[-1]) + 1),
        },
        "row_counts": {
            "raw": raw_row_count,
            "usable_target": len(usable),
            "train": len(train_df),
            "test": len(test_df),
            "baseline_comparable_test": int(comparable_mask.sum()),
        },
        "missingness": {
            "target_rows_dropped": target_missing_count,
            "target_missing": target_missing_count,
            "baseline_test_rows_without_training_group": int((~baseline_valid).sum()),
            "required_feature_missing": {
                column: int(df[column].isna().sum())
                for column in ["district", "crop", "season", "year", "area_ha", "source_districts"]
            },
        },
        "baseline": baseline_metrics,
        "lightgbm": lgbm_metrics,
    }
    (models_dir / "yield_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    metrics = train_yield_models(
        project_root / "data" / "processed" / "yield_2013_2025_clean.csv",
        project_root / "models",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
