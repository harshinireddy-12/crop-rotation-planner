# Profit-Optimized Crop Rotation Planner, Telangana

Districts: Nizamabad, Karimnagar, Warangal, Nalgonda, Mahbubnagar. 13 crops.

## Modules
- src/suitability: season/soil rules and gradient-boosted yield prediction
- src/forecasting: price forecasts, compared with simple baselines
- src/optimizer: rotation plans and profit
- src/xai: SHAP explanations

## Setup (Windows)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## Data rules
- Keep original downloads unchanged in data/raw.
- Never fill missing values with made-up data.
- Record the source link, year and units for each file.
