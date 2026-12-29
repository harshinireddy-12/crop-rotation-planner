# Suitability Data Provenance

- **Training / Benchmark Source:** Kaggle `Crop_recommendation.csv` (2,200 rows; `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`, `label`). Not Telangana-specific.
- **Telangana Context (for reporting & calibration notes):** `data/processed/soil_5_districts_clean.csv` (`Soil_5_Districts`) and NASA POWER / weather sheets (`Weather_Karimnagar_NASA`, `Weather_Daily_5_Districts`).
- **Leakage Rule:** Keep scaling/imputation inside `StratifiedKFold` / `RandomizedSearchCV` folds; output class probabilities `P(suitable | soil, climate)` for Module 3.