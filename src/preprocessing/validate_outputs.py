from pathlib import Path
import pandas as pd

PROCESSED = Path("data/processed")


def main() -> None:
    rules_path = PROCESSED / "rotation_rules.csv"
    prices_path = PROCESSED / "prices_monthly.csv"
    cost_path = PROCESSED / "cost_11_crops_clean.csv"
    yield_path = PROCESSED / "yield_2013_2025_clean.csv"

    assert rules_path.exists(), f"Missing {rules_path}"
    rules = pd.read_csv(rules_path)
    expected_cols = {
        "crop",
        "family",
        "seasons",
        "duration_days",
        "n_effect",
        "water_need",
        "max_consecutive",
    }
    missing_cols = expected_cols - set(rules.columns)
    assert not missing_cols, f"rotation_rules.csv missing columns: {missing_cols}"
    assert rules["crop"].isna().sum() == 0, "Null crop names in rotation_rules.csv"
    assert rules["crop"].nunique() == len(rules), "Duplicate crops in rotation_rules.csv"
    assert (rules["duration_days"] > 0).all(), "Non-positive duration_days"
    assert (rules["max_consecutive"] >= 1).all(), "max_consecutive must be >= 1"

    scoped_crops = set(rules["crop"].str.strip())

    # 1. Prices validation
    if prices_path.exists():
        prices = pd.read_csv(prices_path)
        dups = prices.duplicated(subset=["district", "crop", "month_start"]).sum()
        assert dups == 0, f"Found {dups} duplicate (district, crop, month_start) rows"

        price_crops = set(prices["crop"].dropna().str.strip())
        extra_price_crops = price_crops - scoped_crops
        assert not extra_price_crops, f"Unscoped crops in prices_monthly.csv: {extra_price_crops}"

        non_null_prices = prices["modal_price"].dropna()
        assert (non_null_prices >= 0).all(), "Negative modal_price found"
        print(f"[OK] prices_monthly.csv: {len(prices)} rows, {len(price_crops)} crops, 0 dupes")
    else:
        print(f"[WARN] {prices_path} not found yet; run build_step3.py first")

    # 2. Cost validation
    if cost_path.exists():
        cost = pd.read_csv(cost_path)
        cost_crops = set(cost["crop"].dropna().str.strip())
        assert cost_crops <= scoped_crops, f"Unscoped crops in cost table: {cost_crops - scoped_crops}"
        if "cost_A2FL_rs_per_acre" in cost.columns:
            vals = cost["cost_A2FL_rs_per_acre"].dropna()
            assert (vals >= 0).all(), "Negative cost_A2FL_rs_per_acre found"
        print(f"[OK] cost_11_crops_clean.csv: {len(cost)} rows, {len(cost_crops)} crops")

    # 3. Yield validation
    if yield_path.exists():
        yld = pd.read_csv(yield_path)
        yld_crops = set(yld["crop"].dropna().str.strip())
        assert yld_crops <= scoped_crops, f"Unscoped crops in yield table: {yld_crops - scoped_crops}"
        if "yield_qtl_per_acre" in yld.columns:
            vals = yld["yield_qtl_per_acre"].dropna()
            assert (vals >= 0).all(), "Negative yield_qtl_per_acre found"
        print(f"[OK] yield_2013_2025_clean.csv: {len(yld)} rows, {len(yld_crops)} crops")

    print("ALL VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
