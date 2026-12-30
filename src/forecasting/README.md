# Monthly price forecasting

`forecast_price(district, crop, sowing_date)` returns a harvest-month price
forecast. The harvest month is sowing date plus `duration_days` from
`rotation_rules.csv`.

The price source is `data/raw/prices_monthly.csv`; its `average` column is
copied to `modal_price` by `src/preprocessing/build_prices_monthly.py`.
It is a monthly average in INR/quintal, not a modal mandi price.
`Bengal gram` is mapped to `Chickpea`; district spelling stays `Mahbubnagar`.

Forecasting uses expanding-window walk-forward validation with shared folds.
Naive, Seasonal Naive, SARIMA, Prophet, XGBoost and LightGBM are evaluated.
SARIMA, Prophet and tree models require at least 24 months of recent continuous
history. Otherwise a baseline is used and `is_fallback` is true. Sparse or old
series return `No forecast`.

The horizon is counted from the series' last observed month to the harvest
month. Horizons outside 2-9 months are reported as unreliable/no forecast.
Long gaps are never filled and imputed months are never scored.

Intervals use relative walk-forward errors. If fewer than 20 residuals exist
for a series/horizon/model, relative errors are pooled across series by
horizon. Coverage is measured on untouched 2024-11–2025-10 holdout forecasts,
not on the residuals used to build the intervals. Volatility is the standard
deviation of relative validation forecast errors at that horizon.

`model_horizon_metrics.csv` reports MAE, RMSE, MAPE and improvement over
Seasonal Naive for each model/horizon on a common fold/series set. Prophet is
listed as unavailable because its runtime is blocked by Windows Application
Control; the runtime check is not bypassed.
