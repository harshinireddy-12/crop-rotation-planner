# Profit-Optimized Crop Rotation Planner, Telangana

Districts: Nizamabad, Karimnagar, Warangal, Nalgonda, Mahbubnagar. 13 crops.

## Modules
- src/suitability: season/soil rules and gradient-boosted yield prediction
- src/forecasting: price forecasts, compared with simple baselines
- src/optimizer: advisory response contract; optimization backend is not merged
- src/xai: SHAP explanations
- evaluation: leakage-aware suitability/price benchmarks and simulated backtest reports

## Setup (Windows)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## Data rules
- Keep original downloads unchanged in data/raw.
- Never fill missing values with made-up data.
- Record the source link, year and units for each file.
- Run `python -m evaluation.run_suitability_bench`, `python -m evaluation.run_forecast_bench`,
  `python -m evaluation.run_profit_backtest`, `python -m evaluation.run_ablations`, then
  `python -m evaluation.report_builder` to generate evaluation outputs.
- Evaluation reports are simulated only. Missing cultivation costs are marked
  `uncovered_no_public_download`; they are never treated as zero.

## Monthly price source
- `data/raw/prices_monthly.csv` is the unchanged source copy.
- `src/preprocessing/build_prices_monthly.py` creates `data/processed/prices_monthly.csv`.
- The source's `average` column is written to `modal_price`; it is a monthly average in INR/quintal, not a modal mandi price.
- `Bengal gram` is mapped to `Chickpea`; district spelling remains `Mahbubnagar`.
- Long gaps are not filled. Forecast validation excludes any filled month.
