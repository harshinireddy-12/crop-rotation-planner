"""SHAP explanations for the Step 4 yield model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.suitability.train_yield import build_features
from src.xai.contracts import YieldModelArtifactContract


def validate_feature_alignment(
    features: pd.DataFrame,
    contract: YieldModelArtifactContract,
) -> None:
    """Require exact feature names and ordering declared by Step 4."""

    actual = tuple(features.columns)
    expected = contract.feature_columns
    if actual != expected:
        raise ValueError(
            "Yield feature mismatch: "
            f"expected {list(expected)}, got {list(actual)}"
        )


def _load_yield_artifacts(project_root: Path) -> tuple[Any, YieldModelArtifactContract]:
    contract = YieldModelArtifactContract.load(project_root)
    model = joblib.load(contract.model_path)
    return model, contract


def _prepare_features(
    df: pd.DataFrame,
    contract: YieldModelArtifactContract,
) -> pd.DataFrame:
    features = build_features(df)
    validate_feature_alignment(features, contract)
    return features


def _base_value(value: Any) -> float:
    array = np.asarray(value)
    if array.ndim == 0:
        return float(array)
    if array.size == 1:
        return float(array.reshape(-1)[0])
    raise ValueError(f"Expected scalar SHAP base value, got shape {array.shape}")


def _raw_value(value: Any) -> Any:
    if isinstance(value, pd.Categorical):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def _ranked_features(
    feature_names: list[str],
    raw_values: pd.Series,
    shap_values: np.ndarray,
    positive: bool,
    top_k: int,
) -> list[dict[str, Any]]:
    items = []
    for index, feature in enumerate(feature_names):
        value = float(shap_values[index])
        matches = value >= 0 if positive else value < 0
        if matches:
            items.append(
                {
                    "feature": feature,
                    "raw_value": _raw_value(raw_values.iloc[index]),
                    "shap_value": value,
                }
            )
    items.sort(
        key=lambda item: item["shap_value"],
        reverse=positive,
    )
    return items[:top_k]


def explain_yield_rows(
    df: pd.DataFrame,
    top_k: int = 3,
    project_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Explain candidate rows with the exact Step 4 feature pipeline."""

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    root = project_root or Path(__file__).resolve().parents[2]
    model, contract = _load_yield_artifacts(root)
    features = _prepare_features(df, contract)
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(features))
    if shap_values.ndim != 2 or shap_values.shape != features.shape:
        raise ValueError(
            "Unexpected SHAP value shape: "
            f"expected {features.shape}, got {shap_values.shape}"
        )

    missing_mask = features.isna().any(axis=1)
    predictions = np.asarray(model.predict(features), dtype=float)
    base_value = _base_value(explainer.expected_value)
    feature_names = list(features.columns)
    explanations: list[dict[str, Any]] = []

    for index in range(len(features)):
        row = features.iloc[index]
        if bool(missing_mask.iloc[index]):
            explanations.append(
                {
                    "row_index": df.index[index],
                    "status": "unavailable",
                    "status_reason": "missing required model feature",
                    "base_value": base_value,
                    "predicted_yield": None,
                    "top_positive": [],
                    "top_negative": [],
                }
            )
            continue

        explanations.append(
            {
                "row_index": df.index[index],
                "status": "available",
                "status_reason": None,
                "base_value": base_value,
                "predicted_yield": float(predictions[index]),
                "top_positive": _ranked_features(
                    feature_names,
                    row,
                    shap_values[index],
                    positive=True,
                    top_k=top_k,
                ),
                "top_negative": _ranked_features(
                    feature_names,
                    row,
                    shap_values[index],
                    positive=False,
                    top_k=top_k,
                ),
            }
        )

    return explanations


def compute_global_shap_summary(
    df: pd.DataFrame,
    out_dir: str | Path = "reports/figures",
    project_root: Path | None = None,
) -> pd.DataFrame:
    """Compute mean absolute SHAP values and save bar/beeswarm PNG figures."""

    root = project_root or Path(__file__).resolve().parents[2]
    model, contract = _load_yield_artifacts(root)
    features = _prepare_features(df, contract)
    if features.isna().any(axis=None):
        raise ValueError(
            "Global SHAP summary cannot process missing required model features"
        )

    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(features))
    if shap_values.ndim != 2 or shap_values.shape != features.shape:
        raise ValueError(
            "Unexpected SHAP value shape: "
            f"expected {features.shape}, got {shap_values.shape}"
        )

    summary = pd.DataFrame(
        {
            "feature": list(features.columns),
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)

    output_dir = root / out_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    bar_path = output_dir / "yield_shap_bar.png"
    beeswarm_path = output_dir / "yield_shap_beeswarm.png"

    plt.figure(figsize=(8, 5))
    plot_data = summary.iloc[::-1]
    plt.barh(plot_data["feature"], plot_data["mean_abs_shap"], color="#2F5597")
    plt.xlabel("mean(|SHAP value|)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()

    shap.summary_plot(
        shap_values,
        features,
        plot_type="dot",
        show=False,
        color_bar=True,
        rng=np.random.default_rng(42),
    )
    plt.gcf().set_size_inches(8, 5)
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close()

    return summary
