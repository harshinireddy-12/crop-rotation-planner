# Data Dictionary (Step 3)

- **Districts:** Nizamabad, Warangal, Karimnagar, Nalgonda, Mahbubnagar
- **Seasons:** Kharif, Rabi (optional Summer)
- **Crops:** Paddy, Maize, Cotton, Red Gram, Green Gram, Black Gram, Groundnut, Soybean, Chickpea, Sesame, Jowar, Chilli, Turmeric
- **Mandi Price:** `modal_price` (INR/quintal). The current source's `average` is copied to `modal_price`; this is a monthly average, not a modal/median mandi price. The source's `observations` column is intentionally omitted.
- **Yield:** `yield_per_acre` (quintals/acre; convert from ha via `1 ha = 2.47105 acres`)
- **Cost:** `cost_per_acre` (INR/acre)
- **Imputation:** No price gaps are filled by the Step 5 builder. Forecasting never scores imputed months.
