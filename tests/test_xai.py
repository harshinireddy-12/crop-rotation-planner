from pathlib import Path

import pandas as pd
import pytest

from src.suitability.train_yield import build_features
from src.xai.contracts import YieldModelArtifactContract
from src.xai.explain_sentence import (
    generate_leg_explanation,
    generate_plan_summary,
)
from src.xai.rule_mapper import normalize_leg_signals, normalize_price_band
from src.xai.yield_shap import explain_yield_rows, validate_feature_alignment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YIELD_PATH = PROJECT_ROOT / "data" / "processed" / "yield_2013_2025_clean.csv"


def _valid_shap_row() -> dict:
    rows = pd.read_csv(YIELD_PATH).head(1)
    return explain_yield_rows(rows, project_root=PROJECT_ROOT)[0]


def test_feature_order_parity_and_mismatch() -> None:
    contract = YieldModelArtifactContract.load(PROJECT_ROOT)
    raw = pd.read_csv(YIELD_PATH).head(2)
    features = build_features(raw)
    validate_feature_alignment(features, contract)
    assert tuple(features.columns) == contract.feature_columns

    reordered = features.loc[:, list(reversed(features.columns))]
    with pytest.raises(ValueError, match="Yield feature mismatch"):
        validate_feature_alignment(reordered, contract)

    missing = features.drop(columns=[features.columns[-1]])
    with pytest.raises(ValueError, match="Yield feature mismatch"):
        validate_feature_alignment(missing, contract)


def test_shap_output_sanity() -> None:
    result = _valid_shap_row()
    assert result["status"] == "available"
    assert isinstance(result["base_value"], float)
    assert isinstance(result["predicted_yield"], float)
    assert result["top_positive"]
    assert result["top_negative"]
    assert all(
        isinstance(item["shap_value"], float)
        for item in result["top_positive"] + result["top_negative"]
    )


def test_sentence_normalization_for_eligible_caution_and_ineligible() -> None:
    shap_row = _valid_shap_row()
    eligible_signals = normalize_leg_signals(
        "eligible",
        0.9,
        ["SEASON_OK", "ROTATION_OK", "SOIL_OK"],
        normalize_price_band(2400, 2600, 2900),
    )
    eligible = generate_leg_explanation(
        {
            "district": "Warangal",
            "season": "Kharif",
            "crop": "Rice",
            "prev_crop": "Paddy",
            "status": "eligible",
            "rule_score": 0.9,
        },
        shap_row,
        eligible_signals,
    )
    assert "Eligible" in eligible["sentence"]
    assert "₹2,400–₹2,900/qtl" in eligible["sentence"]

    caution = generate_leg_explanation(
        {
            "district": "Warangal",
            "season": "Rabi",
            "crop": "Rice",
            "prev_crop": "Rice",
            "status": "caution",
            "rule_score": 0.7,
            "reason_codes": ["ROTATION_MONOCULTURE_CAUTION"],
        }
    )
    assert "Caution" in caution["sentence"]
    assert "monoculture" in caution["sentence"].lower()

    ineligible = generate_leg_explanation(
        {
            "district": "Warangal",
            "season": "Summer",
            "crop": "Rice",
            "prev_crop": "Paddy",
            "status": "ineligible",
            "rule_score": 0.0,
            "reason_codes": ["SEASON_MISMATCH"],
        }
    )
    assert "Ineligible" in ineligible["sentence"]
    assert "not supported" in ineligible["sentence"]


def test_missing_price_and_soil_calendar_inputs_are_auditable() -> None:
    result = generate_leg_explanation(
        {
            "district": "Warangal",
            "season": "Kharif",
            "crop": "Rice",
            "prev_crop": None,
            "status": "caution",
            "rule_score": 0.5,
            "reason_codes": [
                "SOIL_DISTRICT_MISSING",
                "SEASON_MISMATCH",
            ],
            "is_first_season": True,
        }
    )
    assert result["data_gaps_clause"].startswith("Data gaps:")
    assert "PRICE_BAND_UNAVAILABLE" in result["flags"]
    assert "soil data" in result["data_gaps_clause"]
    assert "calendar confirmation" in result["data_gaps_clause"]
    assert "₹0" not in result["sentence"]


def test_multi_season_plan_fixture() -> None:
    legs = [
        {
            "district": "Warangal",
            "season": "Kharif",
            "crop": "Rice",
            "prev_crop": None,
            "status": "eligible",
            "rule_score": 0.9,
            "reason_codes": ["SEASON_OK", "ROTATION_OK", "SOIL_OK"],
            "is_first_season": True,
        },
        {
            "district": "Warangal",
            "season": "Rabi",
            "crop": "Chickpea",
            "prev_crop": "Rice",
            "status": "caution",
            "rule_score": 0.7,
            "reason_codes": ["ROTATION_MONOCULTURE_CAUTION"],
        },
        {
            "district": "Warangal",
            "season": "Summer",
            "crop": "Maize",
            "prev_crop": "Chickpea",
            "status": "ineligible",
            "rule_score": 0.0,
            "reason_codes": ["SEASON_MISMATCH"],
        },
    ]
    summary = generate_plan_summary(legs, {"expected_profit": 125000})
    assert "Kharif -> Rabi -> Summer" in summary["headline"]
    assert "1 eligible, 1 caution, 1 ineligible" in summary["headline"]
    assert "SEASON_OK" in summary["key_strengths"]
    assert "ROTATION_MONOCULTURE_CAUTION" in summary["primary_trade_offs"]
    assert "Data gaps:" in summary["data_gaps_clause"]
    assert "simulated model output" in summary["data_gaps_clause"]
