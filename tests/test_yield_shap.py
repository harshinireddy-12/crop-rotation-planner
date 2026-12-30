from pathlib import Path

import pandas as pd
import pytest

from src.xai.contracts import YieldModelArtifactContract
from src.xai.yield_shap import (
    compute_global_shap_summary,
    explain_yield_rows,
    validate_feature_alignment,
)


@pytest.fixture
def valid_yield_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "district": "Adilabad",
                "crop": "Rice",
                "season": "Kharif",
                "year": "2023-2024",
                "area_ha": 100.0,
                "source_districts": 1,
            },
            {
                "district": "Nizamabad",
                "crop": "Maize",
                "season": "Rabi",
                "year": "2024-2025",
                "area_ha": 80.0,
                "source_districts": 2,
            },
        ]
    )


def test_feature_alignment_catches_mismatch(valid_yield_rows: pd.DataFrame) -> None:
    contract = YieldModelArtifactContract.load(Path.cwd())
    mismatched = valid_yield_rows.rename(columns={"area_ha": "area"})

    with pytest.raises(ValueError, match="Yield feature mismatch"):
        validate_feature_alignment(
            pd.DataFrame(
                {
                    "district": mismatched["district"],
                    "crop": mismatched["crop"],
                    "season": mismatched["season"],
                    "year_index": [2023, 2024],
                    "area": mismatched["area"],
                    "source_districts": mismatched["source_districts"],
                }
            ),
            contract,
        )


def test_explain_yield_rows_and_global_summary(
    valid_yield_rows: pd.DataFrame,
    tmp_path: Path,
) -> None:
    explanations = explain_yield_rows(valid_yield_rows)
    assert explanations
    assert explanations[0]["status"] == "available"
    assert explanations[0]["base_value"] == pytest.approx(
        explanations[0]["base_value"]
    )
    assert isinstance(explanations[0]["top_positive"], list)
    assert isinstance(explanations[0]["top_negative"], list)

    summary = compute_global_shap_summary(valid_yield_rows, tmp_path)
    assert summary["mean_abs_shap"].is_monotonic_decreasing
    assert (tmp_path / "yield_shap_bar.png").is_file()
    assert (tmp_path / "yield_shap_beeswarm.png").is_file()
