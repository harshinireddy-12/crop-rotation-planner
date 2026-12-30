from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
PRICE_PATH = PROCESSED_DIR / "prices_monthly.csv"
RULES_PATH = PROCESSED_DIR / "rotation_rules.csv"
EVALUATION_TYPE = "simulated_backtest_not_field_tested"
SEASONS = (
    ("Kharif", "Vanakalam", 6),
    ("Rabi", "Yasangi", 11),
)


def load_observed_prices(path: Path = PRICE_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing processed price CSV: {path}")

    prices = pd.read_csv(path)
    required = {"district", "crop", "month_start", "modal_price"}
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"prices_monthly.csv missing required columns: {sorted(missing)}")

    prices["month_start"] = pd.to_datetime(prices["month_start"], errors="raise")
    prices["modal_price"] = pd.to_numeric(prices["modal_price"], errors="raise")
    if prices.duplicated(["district", "crop", "month_start"]).any():
        raise ValueError("prices_monthly.csv contains duplicate district/crop/month rows")

    imputation_flags = [
        column
        for column in ("is_filled", "is_imputed", "filled", "imputed")
        if column in prices.columns
    ]
    excluded = prices["modal_price"].isna()
    for column in imputation_flags:
        values = prices[column].astype(str).str.strip().str.lower()
        excluded |= values.isin({"1", "true", "yes", "y", "filled", "imputed"})

    observed = prices.loc[~excluded].copy()
    if observed.empty:
        raise ValueError("prices_monthly.csv has no observed, non-imputed price rows")
    return observed.sort_values(["district", "crop", "month_start"]).reset_index(drop=True)


def load_rotation_rules(path: Path = RULES_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing rotation rules CSV: {path}")
    rules = pd.read_csv(path)
    required = {"crop", "seasons", "duration_days"}
    missing = required.difference(rules.columns)
    if missing:
        raise ValueError(f"rotation_rules.csv missing required columns: {sorted(missing)}")
    rules["duration_days"] = pd.to_numeric(rules["duration_days"], errors="raise")
    return rules


def build_walk_forward_windows(
    prices: pd.DataFrame,
    rules: pd.DataFrame,
    min_history: int = 24,
) -> list[dict[str, Any]]:
    """Create common district/season cutoffs with past history and later prices."""
    price_lookup = {
        (row.district, row.crop, row.month_start.to_period("M").to_timestamp()): float(
            row.modal_price
        )
        for row in prices.itertuples(index=False)
    }
    windows: list[dict[str, Any]] = []
    first_year = int(prices["month_start"].dt.year.min())
    last_year = int(prices["month_start"].dt.year.max())

    for district in sorted(prices["district"].dropna().unique()):
        district_prices = prices[prices["district"] == district]
        for year in range(first_year, last_year + 1):
            for season, local_season, month in SEASONS:
                cutoff = pd.Timestamp(year=year, month=month, day=1)
                scoreable_crops: list[str] = []
                for rule in rules.itertuples(index=False):
                    allowed_seasons = {
                        value.strip().lower()
                        for value in str(rule.seasons).split("|")
                    }
                    if season.lower() not in allowed_seasons:
                        continue
                    crop = str(rule.crop)
                    harvest_month = (
                        cutoff + pd.Timedelta(days=int(rule.duration_days))
                    ).to_period("M").to_timestamp()
                    key = (district, crop, harvest_month)
                    if key not in price_lookup or harvest_month <= cutoff:
                        continue
                    past_count = int(
                        (
                            (district_prices["crop"] == crop)
                            & (district_prices["month_start"] <= cutoff)
                        ).sum()
                    )
                    if past_count >= min_history:
                        scoreable_crops.append(crop)

                if scoreable_crops:
                    windows.append(
                        {
                            "window_id": f"{district}-{year}-{season.lower()}",
                            "district": str(district),
                            "year": year,
                            "season": season,
                            "season_local_name": local_season,
                            "cutoff_date": cutoff,
                            "scoreable_crops": sorted(set(scoreable_crops)),
                        }
                    )
    return windows


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)

