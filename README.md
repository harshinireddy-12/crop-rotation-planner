# Profit-Optimized Crop Rotation Planner, Telangana

Districts: Nizamabad, Karimnagar, Warangal, Nalgonda, Mahbubnagar. 13 crops.

## Modules
- src/suitability: season/soil rules and gradient-boosted yield prediction
- src/forecasting: price forecasts, compared with simple baselines
- src/optimizer: advisory response contract; optimization backend is not merged
- src/xai: SHAP explanations
- evaluation: leakage-aware suitability/price benchmarks and simulated backtest reports

## Exact Windows setup (PowerShell)

The repository directory used for these commands is:
`C:\Users\CH.Harshini\Downloads\crop-rotation-planner\crop-rotation-planner`.
If the repository is elsewhere, replace that path with the actual project directory.

```powershell
Set-Location C:\Users\CH.Harshini\Downloads\crop-rotation-planner\crop-rotation-planner
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The existing `.venv` was Python 3.12.14. The requirements install reported every
requirement already satisfied.

## Exact Windows test command

From the activated project directory:

```powershell
python -m pytest tests optimizer/tests
```

This runs the main tests and the optimizer contract tests together. The full
suite currently has a Windows Application Control limitation described below.

## Exact Windows run command

From the activated project directory:

```powershell
streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. The first Streamlit run may ask for an
email address; leave it blank and press Enter.

## Data rules
- Keep original downloads unchanged in data/raw.
- Never fill missing values with made-up data.
- Record the source link, year and units for each file.
- Run `python -m evaluation.run_suitability_bench`, `python -m evaluation.run_forecast_bench`,
  `python -m evaluation.run_profit_backtest`, `python -m evaluation.run_ablations`, then
  `python -m evaluation.report_builder` to generate evaluation outputs.
- Evaluation reports are simulated only. Missing cultivation costs are marked
  `uncovered_no_public_download`; they are never treated as zero.

## Limitations

- The optimizer backend is not merged. The app reports
  `optimizer_unavailable`, and no rotation plans are generated.
- Cultivation costs are not publicly available in this project. Profit and
  backtest outputs are simulated and must not be treated as guaranteed farm
  income.
- Forecasts are unavailable for unknown, sparse, stale, or otherwise
  ineligible series. Missing bands remain explicit.
- The Streamlit app's XAI/SHAP import currently fails on this Windows host
  because Application Control blocks a native scikit-learn DLL used by SHAP.
  The app script therefore cannot render a page on this host.
- `data/processed/yield_2013_2025_clean.csv` is missing. The app's optional
  yield-history loader reports it unavailable, and no missing yield data has
  been invented or filled.
- The full `python -m pytest tests optimizer/tests` command currently stops
  during collection on this Windows host because Application Control blocks
  scikit-learn DLLs `_k_means_minibatch` and `_liblinear`. The optimizer tests
  pass separately, and the unaffected main tests pass separately.
- Prophet runtime may be blocked by Windows Application Control. Forecasting
  then uses its explicit no-forecast/fallback behavior rather than pretending
  a Prophet forecast exists.

## Monthly price source
- `data/raw/prices_monthly.csv` is the unchanged source copy.
- `src/preprocessing/build_prices_monthly.py` creates `data/processed/prices_monthly.csv`.
- The source's `average` column is written to `modal_price`; it is a monthly average in INR/quintal, not a modal mandi price.
- `Bengal gram` is mapped to `Chickpea`; district spelling remains `Mahbubnagar`.
- Long gaps are not filled. Forecast validation excludes any filled month.
