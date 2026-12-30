"""Typed input/output contracts for Step 7 XAI integration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib


@dataclass(frozen=True)
class YieldModelArtifactContract:
    """Required Step 4 yield-model artifacts and their declared feature order."""

    model_path: Path
    feature_metadata_path: Path
    feature_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    target_column: str

    @classmethod
    def load(cls, project_root: Path) -> "YieldModelArtifactContract":
        model_path = project_root / "models" / "yield_lgbm.joblib"
        feature_metadata_path = project_root / "models" / "yield_features.json"

        missing = [
            str(path)
            for path in (model_path, feature_metadata_path)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing required yield artifacts: {missing}")

        joblib.load(model_path)
        metadata = json.loads(feature_metadata_path.read_text(encoding="utf-8"))
        feature_columns = tuple(metadata["feature_columns"])
        categorical_columns = tuple(metadata["categorical_columns"])
        target_column = str(metadata["target_column"])
        return cls(
            model_path=model_path,
            feature_metadata_path=feature_metadata_path,
            feature_columns=feature_columns,
            categorical_columns=categorical_columns,
            target_column=target_column,
        )


@dataclass(frozen=True)
class SuitabilityResultContract:
    """Exact result fields produced by suitability.evaluate_candidates."""

    status: Literal["eligible", "caution", "ineligible"]
    rule_score: float
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class PriceForecastBands:
    """Optional price bands; unavailable is explicit and never fabricated."""

    price_low: float | None = None
    price_mid: float | None = None
    price_high: float | None = None
    price_source_status: Literal["forecast", "unavailable"] = "unavailable"

    def __post_init__(self) -> None:
        if self.price_source_status == "forecast":
            if self.price_low is None or self.price_mid is None or self.price_high is None:
                raise ValueError("Forecast price bands require low, mid, and high values")
        elif self.price_source_status == "unavailable":
            if any(
                value is not None
                for value in (self.price_low, self.price_mid, self.price_high)
            ):
                raise ValueError("Unavailable price bands must not contain values")
        else:
            raise ValueError("Unsupported price_source_status")


@dataclass(frozen=True)
class OptimizerPlanRow:
    """Optional multi-season optimizer plan-row contract."""

    district: str
    season: str
    crop: str
    prev_crop: str | None
    expected_profit: float
    rank: int
