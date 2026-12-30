from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from src.suitability.rules import load_rule_tables, score_crop_candidate

from ._common import OUTPUT_DIR, PROCESSED_DIR, write_csv


SEED = 42
TARGET_NAME = "rule_engine_status_proxy"
CATEGORICAL_FEATURES = ["district", "crop", "season", "previous_crop"]
NUMERIC_FEATURES = ["soil_deficiency_count"]
METRICS = {
    "accuracy": "test_accuracy",
    "f1_macro": "test_f1_macro",
    "f1_weighted": "test_f1_weighted",
}


def _training_data() -> tuple[pd.DataFrame, pd.Series]:
    calendar, rules, soil = load_rule_tables(PROCESSED_DIR)
    districts = sorted(soil["parent_district_5"].dropna().unique())
    crops = sorted(rules["crop"].dropna().unique())
    seasons = ("Kharif", "Rabi")
    previous_crops: tuple[str | None, ...] = (None, *crops)

    records: list[dict[str, object]] = []
    labels: list[str] = []
    for district in districts:
        district_soil = soil[soil["parent_district_5"] == district]
        deficiency_count = int(
            district_soil["nutrient_level"]
            .astype("string")
            .str.contains("defic|low", case=False, regex=True, na=False)
            .sum()
        )
        for crop in crops:
            for season in seasons:
                for previous_crop in previous_crops:
                    decision = score_crop_candidate(
                        str(district),
                        season,
                        str(crop),
                        previous_crop,
                        calendar,
                        rules,
                        soil,
                    )
                    records.append(
                        {
                            "district": str(district),
                            "crop": str(crop),
                            "season": season,
                            "previous_crop": previous_crop or "NO_PREVIOUS_CROP",
                            "soil_deficiency_count": deficiency_count,
                        }
                    )
                    labels.append(decision.status)

    features = pd.DataFrame.from_records(records)
    target = pd.Series(labels, name=TARGET_NAME, dtype="string")
    if target.nunique() < 2:
        raise ValueError("Rule-derived suitability target has fewer than two classes")
    if int(target.value_counts().min()) < 5:
        raise ValueError("Each rule-derived suitability class needs at least 5 samples")
    return features, target


def _preprocessor() -> ColumnTransformer:
    encoder_options: dict[str, object] = {"handle_unknown": "ignore"}
    if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
        encoder_options["sparse_output"] = False
    else:
        encoder_options["sparse"] = False
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(**encoder_options), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def _models(n_classes: int) -> dict[str, object]:
    if importlib.util.find_spec("lightgbm") is not None:
        from lightgbm import LGBMClassifier

        primary = LGBMClassifier(
            objective="binary" if n_classes == 2 else "multiclass",
            random_state=SEED,
            n_estimators=100,
            verbosity=-1,
            n_jobs=1,
        )
        primary_name = "LightGBMClassifier"
    else:
        primary = HistGradientBoostingClassifier(random_state=SEED)
        primary_name = "HistGradientBoostingClassifier"

    return {
        primary_name: primary,
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=1
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(random_state=SEED),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
    }


def run_benchmark(output_path: Path | None = None) -> pd.DataFrame:
    features, target = _training_data()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    split_indices = list(folds.split(features, target))
    rows: list[dict[str, object]] = []

    for name, classifier in _models(int(target.nunique())).items():
        pipeline = Pipeline(
            steps=[("preprocess", _preprocessor()), ("classifier", classifier)]
        )
        results = cross_validate(
            pipeline,
            features,
            target,
            cv=split_indices,
            scoring={
                "accuracy": "accuracy",
                "f1_macro": "f1_macro",
                "f1_weighted": "f1_weighted",
            },
            n_jobs=1,
            error_score="raise",
        )
        row: dict[str, object] = {
            "model": name,
            "target": TARGET_NAME,
            "target_caveat": (
                "Proxy labels from src.suitability.rules; no independently observed "
                "suitability labels are present in the workspace."
            ),
            "n_samples": len(target),
            "n_classes": int(target.nunique()),
            "cv": "5-fold StratifiedKFold(shuffle=True, random_state=42)",
        }
        for output_name, score_name in METRICS.items():
            values = np.asarray(results[score_name], dtype=float)
            row[f"{output_name}_mean"] = float(values.mean())
            row[f"{output_name}_std"] = float(values.std(ddof=1))
        rows.append(row)

    result = pd.DataFrame(rows)
    write_csv(result, output_path or OUTPUT_DIR / "suitability_benchmark.csv")
    return result


def main() -> None:
    result = run_benchmark()
    print(result[["model", "accuracy_mean", "f1_macro_mean", "f1_weighted_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()

