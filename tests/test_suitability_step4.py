from pathlib import Path
import unittest

import pandas as pd

from src.suitability import evaluate_candidates, score_crop_candidate
from src.suitability.train_yield import build_features


class SuitabilityStep4Test(unittest.TestCase):
    def test_evaluate_candidates_returns_statuses_and_reason_codes(self):
        processed_dir = Path(__file__).resolve().parents[1] / "data" / "processed"

        cases = {
            "kharif_none": evaluate_candidates(
                "Karimnagar", "Kharif", ["Paddy", "Cotton"], None, processed_dir
            ),
            "kharif_prior": evaluate_candidates(
                "Karimnagar", "Kharif", ["Paddy", "Cotton"], "Maize", processed_dir
            ),
            "rabi_none": evaluate_candidates(
                "Karimnagar", "Rabi", ["Cotton", "Maize"], None, processed_dir
            ),
            "rabi_prior": evaluate_candidates(
                "Karimnagar", "Rabi", ["Cotton", "Maize"], "Paddy", processed_dir
            ),
        }

        for frame in cases.values():
            self.assertLessEqual(
                set(frame["status"]), {"eligible", "caution", "ineligible"}
            )
        self.assertIn("ROTATION_NO_PREV", cases["kharif_none"]["reason_codes"].iloc[0])
        self.assertIn("ROTATION_OK", cases["kharif_prior"]["reason_codes"].iloc[0])
        self.assertIn("ROTATION_NO_PREV", cases["rabi_none"]["reason_codes"].iloc[0])
        self.assertIn("ROTATION_OK", cases["rabi_prior"]["reason_codes"].iloc[0])
        self.assertIn("SEASON_MISMATCH", cases["rabi_prior"]["reason_codes"].iloc[0])

    def test_explicit_statuses_include_eligible_and_ineligible(self):
        calendar = pd.DataFrame(
            {"crop": ["Paddy", "Cotton"], "season": ["Kharif", "Kharif"]}
        )
        rules = pd.DataFrame(
            {
                "crop": ["Paddy", "Cotton"],
                "seasons": ["Kharif|Rabi", "Kharif"],
                "n_effect": ["depleting", "depleting"],
                "water_need": ["high", "medium"],
                "max_consecutive": [1, 1],
            }
        )
        soil = pd.DataFrame(
            {
                "parent_district_5": ["Karimnagar"],
                "nutrient_level": ["Sufficient"],
            }
        )

        eligible = score_crop_candidate(
            "Karimnagar", "Kharif", "Paddy", "Maize", calendar, rules, soil
        )
        ineligible = score_crop_candidate(
            "Karimnagar", "Rabi", "Cotton", "Paddy", calendar, rules, soil
        )

        self.assertEqual(eligible.status, "eligible")
        self.assertIn("SEASON_OK", eligible.reason_codes)
        self.assertEqual(ineligible.status, "ineligible")
        self.assertIn("SEASON_MISMATCH", ineligible.reason_codes)

    def test_build_features_preserves_rows_and_order(self):
        df = pd.DataFrame(
            {
                "district": ["Karimnagar", "Nalgonda"],
                "crop": ["Paddy", "Maize"],
                "season": ["Kharif", "Rabi"],
                "year": ["2019-2020", "2020-2021"],
                "area_ha": [10.0, 20.0],
                "source_districts": [1, 2],
            }
        )

        features = build_features(df)

        self.assertEqual(features.index.tolist(), df.index.tolist())
        self.assertEqual(
            features.columns.tolist(),
            [
                "district",
                "crop",
                "season",
                "year_index",
                "area_ha",
                "source_districts",
            ],
        )
        self.assertEqual(features["year_index"].tolist(), [2019.0, 2020.0])


if __name__ == "__main__":
    unittest.main()
