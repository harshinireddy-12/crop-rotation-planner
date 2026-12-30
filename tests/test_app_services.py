from pathlib import Path

from app.pdf_export import _profit, build_rotation_report_pdf
from app.services import (
    enrich_plans_with_xai,
    get_available_districts,
    get_district_soil_defaults,
    run_price_forecast,
    run_suitability,
)


EXPECTED_DISTRICTS = {
    "Nizamabad",
    "Warangal",
    "Karimnagar",
    "Nalgonda",
    "Mahabubnagar",
}


def test_available_districts_and_soil_defaults() -> None:
    districts = set(get_available_districts())
    assert EXPECTED_DISTRICTS.issubset(districts)

    soil = get_district_soil_defaults("Warangal")
    assert soil["status"] in {"ready", "unavailable"}
    if soil["status"] == "ready":
        assert soil["rows"]
    else:
        assert soil["error"]


def test_standard_suitability_records() -> None:
    result = run_suitability("Warangal", "Kharif")
    assert result["status"] == "ready"
    assert result["records"]
    assert all(
        {"status", "rule_score", "reason_codes"}.issubset(record)
        for record in result["records"]
    )


def test_repeated_crop_leg_is_caution_and_explained() -> None:
    suitability = run_suitability("Warangal", "Kharif", prev_crop="Black gram")
    repeated = next(
        (
            record
            for record in suitability["records"]
            if str(record.get("crop", "")).lower() == "black gram"
        ),
        None,
    )
    assert repeated is not None
    assert repeated["status"] == "caution"

    plan = {
        "district": "Warangal",
        "season": "Kharif",
        "crop": "Rice",
        "prev_crop": "Black gram",
        "status": repeated["status"],
        "rule_score": repeated["rule_score"],
        "reason_codes": repeated["reason_codes"],
        "price_band": None,
    }
    enriched = enrich_plans_with_xai([plan])
    sentence = enriched[0]["xai"]["sentence"]
    assert enriched[0]["xai"]["status"] in {"eligible", "caution", "ineligible"}
    assert "Data gaps:" in enriched[0]["xai"]["data_gaps_clause"]
    assert "simulated" in sentence.lower()


def test_missing_price_and_data_gaps_are_explicit() -> None:
    price = run_price_forecast("Unknown district", "Unknown crop")
    assert price["price_source_status"] == "unavailable"
    assert "PRICE_BAND_UNAVAILABLE" in price["flags"]
    assert price["price_low"] is None
    assert price["price_mid"] is None
    assert price["price_high"] is None

    enriched = enrich_plans_with_xai(
        [
            {
                "district": "Warangal",
                "season": "Kharif",
                "crop": "Rice",
                "prev_crop": None,
                "status": "caution",
                "rule_score": 0.5,
                "reason_codes": ["SOIL_DISTRICT_MISSING"],
                "price_band": price,
            }
        ],
        yield_df=None,
    )
    gap_clause = enriched[0]["xai"]["data_gaps_clause"]
    assert gap_clause.startswith("Data gaps:")
    assert "soil" in gap_clause.lower()


def test_pdf_export_is_in_memory_and_handles_missing_data(tmp_path: Path) -> None:
    before = set(tmp_path.glob("*.pdf"))
    pdf_bytes = build_rotation_report_pdf(
        {
            "district": "Warangal",
            "season": "Kharif",
            "horizon": 3,
            "previous_crop": None,
            "soil_profile": {"N": None, "P": None, "K": None, "pH": None},
        },
        {
            "plans": [],
            "plan_summary": {
                "headline": "Unavailable",
                "data_gaps_clause": "Data gaps: soil and price unavailable.",
                "leg_explanations": [],
            },
            "price": {"price_source_status": "unavailable"},
        },
    )
    after = set(tmp_path.glob("*.pdf"))
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000
    assert _profit(125000) == "Rs. 125,000"
    assert "\u20b9".encode() not in pdf_bytes
    assert b"\xef\xbf\xbd" not in pdf_bytes
    assert before == after
