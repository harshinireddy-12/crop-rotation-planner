from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from src.xai.plots import _save_signed_bar


def test_signed_shap_plot_writes_png(tmp_path: Path) -> None:
    path = tmp_path / "local.png"
    _save_signed_bar(
        {
            "top_positive": [
                {"feature": "area_ha", "raw_value": 100, "shap_value": 0.25}
            ],
            "top_negative": [
                {"feature": "crop", "raw_value": "Rice", "shap_value": -0.5}
            ],
        },
        "Test local SHAP",
        path,
    )
    assert path.is_file()
    assert path.stat().st_size > 0
