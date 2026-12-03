"""Builds the match-level feature table used identically in training and inference (PRD §8, §10)."""
from __future__ import annotations

import pandas as pd

from ..config import CONFIG, Config
from ..models.elo_model import compute_elo
from .fatigue import fatigue_features
from .form import attach_asof, form_states, team_long

TEAM_FEATURES = [
    "points_5", "points_10", "points_ewm", "gf_5", "ga_5", "gf_10", "ga_10", "gf_ewm", "ga_ewm",
    "sot_for_5", "sot_against_5", "sot_for_ewm", "sot_against_ewm", "xg_for_5", "xg_against_5", "xgd_5",
    "gd_10", "ppg_home_5", "ppg_away_5",
    "rest_days", "matches_last_7d", "matches_last_14d", "fatigue",
]


def build_match_features(matches: pd.DataFrame, cfg: Config = CONFIG) -> tuple[pd.DataFrame, dict[str, float]]:
    """One row per league match with home_*/away_* pre-match features, Elo and data-quality flags."""
    rated, ratings = compute_elo(matches, cfg.elo)
    long = team_long(matches)
    states = form_states(long, cfg.form_half_life_days)

    fat_source = long if cfg.include_cups_in_fatigue else long[long["competition"] == "LEAGUE"]
    fat = fatigue_features(fat_source)

    df = rated.reset_index(drop=True)
    df = attach_asof(df, states, "home_", "home_team")
    df = attach_asof(df, states, "away_", "away_team")
    for side in ("home", "away"):
        f = fat.rename(columns={c: f"{side}_{c}" for c in fat.columns if c not in ("match_id", "team")})
        df = df.merge(f.rename(columns={"team": f"{side}_team"}), on=["match_id", f"{side}_team"], how="left")

    df["elo_diff"] = df["elo_home_pre"] - df["elo_away_pre"]
    df["form_diff"] = df["home_points_ewm"] - df["away_points_ewm"]
    df["sot_diff"] = df["home_sot_for_ewm"] - df["away_sot_for_ewm"]
    df["rest_diff"] = df["home_rest_days"] - df["away_rest_days"]
    df["has_xg"] = df["home_xg_for_5"].notna() & df["away_xg_for_5"].notna()
    df["data_quality"] = df.apply(_quality, axis=1)
    return df, ratings


def _quality(r) -> str:
    if pd.isna(r["home_points_5"]) or pd.isna(r["away_points_5"]):
        return "low: no recent league history for one team"
    if not r["has_xg"]:
        return "medium: no xG, shots-on-target proxy used"
    return "high"


def match_feature_columns() -> list[str]:
    cols = ["elo_home_pre", "elo_away_pre", "elo_diff", "form_diff", "sot_diff", "rest_diff"]
    for side in ("home", "away"):
        cols += [f"{side}_{c}" for c in TEAM_FEATURES]
    return cols
