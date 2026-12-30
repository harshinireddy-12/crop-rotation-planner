from src.xai.explain_sentence import (
    generate_leg_explanation,
    generate_plan_summary,
)
from src.xai.rule_mapper import normalize_leg_signals, normalize_price_band


def test_eligible_leg_with_shap_and_valid_price() -> None:
    signals = normalize_leg_signals(
        "eligible",
        0.9,
        ["SEASON_OK", "ROTATION_OK", "SOIL_OK"],
        normalize_price_band(2400, 2600, 2900),
    )
    result = generate_leg_explanation(
        {
            "district": "Warangal",
            "season": "Kharif",
            "crop": "Rice",
            "prev_crop": "Paddy",
            "status": "eligible",
            "rule_score": 0.9,
            "reason_codes": ["SEASON_OK", "ROTATION_OK", "SOIL_OK"],
        },
        {
            "status": "available",
            "top_positive": [
                {"feature": "area_ha", "raw_value": 100, "shap_value": 0.4}
            ],
            "top_negative": [
                {"feature": "crop", "raw_value": "Rice", "shap_value": -0.2}
            ],
        },
        signals,
    )
    assert "Eligible" in result["sentence"]
    assert "area_ha" in result["sentence"]
    assert "₹2,400–₹2,900/qtl" in result["sentence"]
    assert "not guaranteed farm income" in result["sentence"]
    assert result["data_gaps_clause"] == ""


def test_caution_and_ineligible_leg_wording() -> None:
    caution = generate_leg_explanation(
        {
            "district": "Warangal",
            "season": "Rabi",
            "crop": "Rice",
            "prev_crop": "Rice",
            "status": "caution",
            "rule_score": 0.7,
            "reason_codes": ["SEASON_OK", "ROTATION_MONOCULTURE_CAUTION"],
        }
    )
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
    assert "Caution" in caution["sentence"]
    assert "monoculture" in caution["sentence"]
    assert "Ineligible" in ineligible["sentence"]
    assert "season is not supported" in ineligible["sentence"]


def test_missing_inputs_produce_separate_data_gaps() -> None:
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
                "ROTATION_RULE_MISSING",
                "SEASON_MISMATCH",
            ],
            "is_first_season": False,
        }
    )
    assert result["data_gaps_clause"].startswith("Data gaps:")
    assert "soil data" in result["data_gaps_clause"]
    assert "calendar confirmation" in result["data_gaps_clause"]
    assert "price forecast band" in result["data_gaps_clause"]
    assert "Data gaps:" not in result["sentence"]
    assert "₹0" not in result["sentence"]


def test_multi_season_plan_summary() -> None:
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
            "reason_codes": ["SEASON_OK", "ROTATION_MONOCULTURE_CAUTION"],
        },
    ]
    summary = generate_plan_summary(
        legs,
        {"expected_profit": 125000},
    )
    assert "Warangal" in summary["headline"]
    assert "Kharif -> Rabi" in summary["headline"]
    assert "1 eligible, 1 caution" in summary["headline"]
    assert "₹125,000" in summary["headline"]
    assert "Data gaps:" in summary["data_gaps_clause"]
    assert "simulated model output" in summary["data_gaps_clause"]
