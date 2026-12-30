from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "prices_monthly.csv"
OUT = ROOT / "data" / "processed" / "prices_monthly.csv"


def main() -> None:
    if not RAW.exists():
        raise FileNotFoundError(f"Missing raw price CSV: {RAW}")

    raw = pd.read_csv(RAW)
    required = {"crop", "district", "month", "average", "observations"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Raw price CSV missing columns: {sorted(missing)}")

    output = raw.loc[:, ["district", "crop", "month", "average"]].copy()
    output["district"] = output["district"].str.strip()
    output["crop"] = output["crop"].str.strip().replace({
        "Bengal gram": "Chickpea",
        "Red gram": "Red Gram",
        "Green gram": "Green Gram",
        "Black gram": "Black Gram",
    })
    output["month_start"] = pd.to_datetime(
        output.pop("month"), format="%Y-%m", errors="raise"
    ).dt.strftime("%Y-%m-01")
    output["modal_price"] = pd.to_numeric(output.pop("average"), errors="raise")

    if output["district"].eq("Mahabubnagar").any():
        output["district"] = output["district"].replace(
            {"Mahabubnagar": "Mahbubnagar"}
        )
    if output["district"].ne("Mahbubnagar").all():
        raise ValueError("Mahbubnagar spelling was not found")
    if output["modal_price"].isna().any() or (output["modal_price"] < 0).any():
        raise ValueError("modal_price contains missing or negative values")
    if output.duplicated(["district", "crop", "month_start"]).any():
        raise ValueError("Duplicate district/crop/month_start rows")

    output = output.loc[:, ["district", "crop", "month_start", "modal_price"]]
    output.to_csv(OUT, index=False)
    print(f"Wrote {len(output)} rows to {OUT}")


if __name__ == "__main__":
    main()
