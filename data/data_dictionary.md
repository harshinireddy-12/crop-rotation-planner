# Data Dictionary (Step 3)

- **Districts:** Nizamabad, Warangal, Karimnagar, Nalgonda, Mahabubnagar
- **Seasons:** Kharif, Rabi (optional Summer)
- **Crops:** Paddy, Maize, Cotton, Red Gram, Green Gram, Black Gram, Groundnut, Soybean, Chickpea, Sesame, Jowar, Chilli, Turmeric
- **Mandi Price:** `price_per_quintal` (INR/quintal, monthly modal price; keep `raw_modal_price` before winsorizing)
- **Yield:** `yield_per_acre` (quintals/acre; convert from ha via `1 ha = 2.47105 acres`)
- **Cost:** `cost_per_acre` (INR/acre)
- **Imputation:** Interpolate only short gaps (<= 2 months) with `is_imputed` flag; never interpolate multi-year gaps
