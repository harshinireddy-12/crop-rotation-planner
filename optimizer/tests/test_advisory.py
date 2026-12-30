from optimizer.advisory import build_advisory_response


def test_response_has_frontend_contract_keys_and_shap_slots():
    response = build_advisory_response(
        plans=[
            {
                "sequence": ["Cotton", "Chickpea"],
                "suitability_score": 0.87,
                "price_forecast": {"point": 6200, "low": 5800, "high": 6600},
                "gross_revenue": 50000,
                "cost_of_cultivation": 18000,
                "soil_bonus_value": 1200,
                "net_profit": 33200,
                "applied_rules": ["rotation_ok", "soil_ok"],
                "cost_source": "district_cost_table",
            }
        ],
        district="Warangal",
        horizon_seasons=2,
        model_mode="trained",
    )

    assert set(response) == {"metadata", "ranked_plans", "explanations"}
    assert set(response["metadata"]) >= {
        "district",
        "seasons",
        "horizon_seasons",
        "model_mode",
        "data_quality",
    }
    assert response["ranked_plans"][0]["price_forecast"] == {
        "point": 6200.0,
        "low": 5800.0,
        "high": 6600.0,
        "unit": "INR/quintal",
    }
    assert set(response["explanations"]["shap_contributions"]) == {
        "soil_npk_ph",
        "weather",
        "price_forecast",
        "rotation_rule",
    }


def test_plans_are_ranked_by_net_profit_descending():
    response = build_advisory_response(
        plans=[
            {"sequence": ["Crop A"], "net_profit": 10},
            {"sequence": ["Crop B"], "net_profit": 30},
            {"sequence": ["Crop C"], "net_profit": 20},
        ],
        district="Warangal",
        horizon_seasons=2,
        model_mode="trained",
    )

    assert [plan["sequence"] for plan in response["ranked_plans"]] == [
        ["Crop B"],
        ["Crop C"],
        ["Crop A"],
    ]
    assert [plan["rank"] for plan in response["ranked_plans"]] == [1, 2, 3]


def test_missing_and_uncovered_costs_are_reported():
    response = build_advisory_response(
        plans=[
            {
                "sequence": ["Cotton", "Chickpea"],
                "net_profit": 12000,
                "cost_source": "uncovered_no_public_download",
            }
        ],
        district="Warangal",
        horizon_seasons=2,
    )

    quality = response["metadata"]["data_quality"]
    assert quality["missing_cost"] is True
    assert quality["uncovered_no_public_download"] is True
    assert quality["dummy_model_warning"] is True
    assert any("uncovered_no_public_download" in warning for warning in quality["warnings"])
    assert any("Dummy model" in warning for warning in quality["warnings"])
