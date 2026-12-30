import pytest

from src.xai.rule_mapper import (
    map_reason_code,
    normalize_leg_signals,
    normalize_price_band,
)


@pytest.mark.parametrize(
    ("code", "severity", "is_missing"),
    [
        ("SEASON_OK", "ok", False),
        ("SEASON_MISMATCH", "blocked", False),
        ("ROTATION_MONOCULTURE_CAUTION", "caution", False),
        ("SOIL_DEFICIENCY_FLAG", "missing_data", True),
        ("ROTATION_RULE_MISSING", "missing_data", True),
        ("SOIL_DISTRICT_MISSING", "missing_data", True),
        ("NOT_IN_RULES", "missing_data", True),
    ],
)
def test_reason_codes_are_mapped_explicitly(
    code: str,
    severity: str,
    is_missing: bool,
) -> None:
    mapped = map_reason_code(code)
    assert mapped.severity == severity
    assert mapped.is_missing_flag is is_missing
    if code == "NOT_IN_RULES":
        assert mapped.code == "UNKNOWN_REASON_CODE"
        assert "NOT_IN_RULES" in mapped.label


def test_valid_price_band_formatting_and_spread() -> None:
    band = normalize_price_band(2400, 2600, 2900)
    assert band["price_source_status"] == "forecast"
    assert band["formatted_range"] == "₹2,400–₹2,900/qtl"
    assert band["formatted_midpoint"] == "₹2,600/qtl"
    assert band["band_width"] == 500
    assert band["band_width_pct"] == pytest.approx(500 / 2600 * 100)
    assert band["flags"] == []


def test_missing_price_band_has_explicit_unavailable_status() -> None:
    band = normalize_price_band(None, 2600, None)
    assert band["price_source_status"] == "unavailable"
    assert band["price_low"] is None
    assert band["price_mid"] is None
    assert band["price_high"] is None
    assert band["flags"] == ["PRICE_BAND_UNAVAILABLE"]
    assert 0 not in (
        band["price_low"],
        band["price_mid"],
        band["price_high"],
    )


@pytest.mark.parametrize(
    ("low", "mid", "high"),
    [
        (2900, 2600, 2400),
        (2400, 2900, 2600),
        ("bad", 2600, 2900),
        (2400, float("nan"), 2900),
    ],
)
def test_invalid_price_bands_are_explicit(
    low: object,
    mid: object,
    high: object,
) -> None:
    band = normalize_price_band(low, mid, high)
    assert band["price_source_status"] == "unavailable"
    assert band["flags"] == ["PRICE_BAND_INVALID"]
    assert band["formatted_range"] is None


def test_leg_signals_combine_suitability_and_price() -> None:
    signals = normalize_leg_signals(
        "caution",
        0.75,
        ["SEASON_OK", "ROTATION_MONOCULTURE_CAUTION"],
        normalize_price_band(2400, 2600, 2900),
    )
    assert signals["rule_status"] == "caution"
    assert signals["rule_score"] == 0.75
    assert [item.code for item in signals["ok_items"]] == ["SEASON_OK"]
    assert [item.code for item in signals["caution_items"]] == [
        "ROTATION_MONOCULTURE_CAUTION"
    ]
    assert signals["price_band"]["price_source_status"] == "forecast"
