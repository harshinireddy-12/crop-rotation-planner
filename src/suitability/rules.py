from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


CALENDAR_COLUMNS = {"crop", "season"}
RULE_COLUMNS = {"crop", "seasons", "n_effect", "water_need", "max_consecutive"}
SOIL_COLUMNS = {"parent_district_5", "nutrient_level"}


@dataclass(frozen=True)
class SuitabilityDecision:
    district: str
    season: str
    crop: str
    prev_crop: str | None
    status: str
    rule_score: float
    reason_codes: list[str]


def _norm(value: object) -> str:
    if value is None or value is pd.NA or value is pd.NaT:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip().lower()


def _require_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")


def _calendar_season_matches(value: object, requested_season: str) -> bool:
    season = _norm(value)
    requested = _norm(requested_season)
    return season == requested or season.startswith(f"{requested} (")


def load_rule_tables(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = {
        "crop_calendar_pjtsau.csv": processed_dir / "crop_calendar_pjtsau.csv",
        "rotation_rules.csv": processed_dir / "rotation_rules.csv",
        "soil_5_districts_clean.csv": processed_dir / "soil_5_districts_clean.csv",
    }
    missing_paths = [str(path) for path in paths.values() if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(f"Missing required rule input(s): {missing_paths}")

    calendar_df = pd.read_csv(paths["crop_calendar_pjtsau.csv"])
    rules_df = pd.read_csv(paths["rotation_rules.csv"])
    soil_df = pd.read_csv(paths["soil_5_districts_clean.csv"])

    _require_columns(calendar_df, CALENDAR_COLUMNS, "crop_calendar_pjtsau.csv")
    _require_columns(rules_df, RULE_COLUMNS, "rotation_rules.csv")
    _require_columns(soil_df, SOIL_COLUMNS, "soil_5_districts_clean.csv")
    return calendar_df, rules_df, soil_df


def score_crop_candidate(
    district: str,
    season: str,
    crop: str,
    prev_crop: str | None,
    calendar_df: pd.DataFrame,
    rules_df: pd.DataFrame,
    soil_df: pd.DataFrame,
) -> SuitabilityDecision:
    reasons: list[str] = []
    season_score = 0.0
    rotation_score = 0.8
    soil_score = 0.5
    hard_block = False
    caution = False

    calendar_rows = calendar_df[calendar_df["crop"].map(_norm) == _norm(crop)]
    season_rows = calendar_rows[
        calendar_rows["season"].map(lambda value: _calendar_season_matches(value, season))
    ]
    if season_rows.empty:
        hard_block = True
        reasons.append("SEASON_MISMATCH")
    else:
        season_score = 1.0
        reasons.append("SEASON_OK")

    rule_rows = rules_df[rules_df["crop"].map(_norm) == _norm(crop)]
    if rule_rows.empty:
        hard_block = True
        reasons.append("ROTATION_RULE_MISSING")
    else:
        allowed_seasons = {
            _norm(value)
            for raw in rule_rows.iloc[0]["seasons"].split("|")
            for value in [raw]
        }
        if _norm(season) not in allowed_seasons:
            hard_block = True
            reasons.append("CROP_SEASON_NOT_ALLOWED")

    if prev_crop is None or _norm(prev_crop) == "":
        reasons.append("ROTATION_NO_PREV")
    elif _norm(prev_crop) == _norm(crop):
        rotation_score = 0.2
        caution = True
        reasons.append("ROTATION_MONOCULTURE_CAUTION")
    else:
        reasons.append("ROTATION_OK")

    district_rows = soil_df[
        soil_df["parent_district_5"].map(_norm) == _norm(district)
    ]
    if district_rows.empty:
        soil_score = 0.5
        caution = True
        reasons.append("SOIL_DISTRICT_MISSING")
    else:
        deficient = district_rows["nutrient_level"].map(_norm).str.contains(
            "defic|low", regex=True, na=False
        )
        deficiency_count = int(deficient.sum())
        if deficiency_count:
            soil_score = max(0.2, 1.0 - min(0.8, 0.05 * deficiency_count))
            caution = True
            reasons.append("SOIL_DEFICIENCY_FLAG")
        else:
            soil_score = 1.0
            reasons.append("SOIL_OK")

    if hard_block:
        status = "ineligible"
        score = 0.0
    else:
        score = round(
            0.4 * season_score + 0.35 * rotation_score + 0.25 * soil_score,
            4,
        )
        status = "caution" if caution else "eligible"

    return SuitabilityDecision(
        district=district,
        season=season,
        crop=crop,
        prev_crop=prev_crop,
        status=status,
        rule_score=score,
        reason_codes=reasons,
    )


def evaluate_candidates(
    district: str,
    season: str,
    crops: Iterable[str],
    prev_crop: str | None,
    processed_dir: Path,
) -> pd.DataFrame:
    calendar_df, rules_df, soil_df = load_rule_tables(processed_dir)
    rows = [
        score_crop_candidate(
            district,
            season,
            crop,
            prev_crop,
            calendar_df,
            rules_df,
            soil_df,
        ).__dict__
        for crop in crops
    ]
    return pd.DataFrame(rows)
