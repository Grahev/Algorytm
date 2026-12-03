"""Team form (PRD §8.1–8.2): rolling averages and time-decayed (exponential) form.

Every value is computed *after* a finished match and then attached to later matches with a
strictly-earlier as-of join, so a match never sees its own result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data_pipeline.sources import FINISHED

ROLL_STATS = ("points", "gf", "ga", "sot_for", "sot_against", "xg_for", "xg_against")


def team_long(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match (team perspective)."""
    base = ["match_id", "competition", "season", "kickoff_at", "status"]
    h = matches[base].assign(
        team=matches["home_team"], opponent=matches["away_team"], is_home=1,
        gf=matches["home_goals"], ga=matches["away_goals"],
        sot_for=matches["home_sot"], sot_against=matches["away_sot"],
        xg_for=matches["home_xg"], xg_against=matches["away_xg"])
    a = matches[base].assign(
        team=matches["away_team"], opponent=matches["home_team"], is_home=0,
        gf=matches["away_goals"], ga=matches["home_goals"],
        sot_for=matches["away_sot"], sot_against=matches["home_sot"],
        xg_for=matches["away_xg"], xg_against=matches["home_xg"])
    long = pd.concat([h, a], ignore_index=True)
    long["points"] = np.select([long["gf"] > long["ga"], long["gf"] == long["ga"]], [3.0, 1.0], 0.0)
    long.loc[long["gf"].isna(), "points"] = np.nan
    return long.sort_values(["team", "kickoff_at"]).reset_index(drop=True)


def form_states(long: pd.DataFrame, half_life_days: float) -> pd.DataFrame:
    """Per team, the form state right after each finished league match."""
    fin = long[(long["status"] == FINISHED) & (long["competition"] == "LEAGUE")].copy()
    out = []
    for team, g in fin.groupby("team", sort=False):
        g = g.sort_values("kickoff_at")
        s = pd.DataFrame({"team": team, "kickoff_at": g["kickoff_at"].to_numpy()})
        for stat in ROLL_STATS:
            v = g[stat].astype(float)
            s[f"{stat}_5"] = v.rolling(5, min_periods=1).mean().to_numpy()
            s[f"{stat}_10"] = v.rolling(10, min_periods=1).mean().to_numpy()
        times = g["kickoff_at"].dt.tz_convert(None)
        for stat in ("points", "gf", "ga", "sot_for", "sot_against"):
            s[f"{stat}_ewm"] = g[stat].astype(float).ewm(
                halflife=pd.Timedelta(days=half_life_days), times=times).mean().to_numpy()
        # venue-specific form: last 5 home games / last 5 away games
        for flag, name in ((1, "home"), (0, "away")):
            venue = g.loc[g["is_home"] == flag, "points"].rolling(5, min_periods=1).mean()
            s[f"ppg_{name}_5"] = venue.reindex(g.index).ffill().to_numpy()
        out.append(s)
    states = pd.concat(out, ignore_index=True)
    states["xgd_5"] = states["xg_for_5"] - states["xg_against_5"]
    states["gd_10"] = states["gf_10"] - states["ga_10"]
    return states


def attach_asof(rows: pd.DataFrame, states: pd.DataFrame, prefix: str, team_col: str) -> pd.DataFrame:
    """Attach the latest state strictly before each row's kickoff (no leakage)."""
    left = rows[["match_id", team_col, "kickoff_at"]].rename(columns={team_col: "team"}).copy()
    left["_order"] = np.arange(len(left))
    merged = pd.merge_asof(
        left.sort_values("kickoff_at"), states.sort_values("kickoff_at"),
        on="kickoff_at", by="team", direction="backward", allow_exact_matches=False)
    merged = merged.sort_values("_order").drop(columns=["_order", "team", "match_id", "kickoff_at"])
    merged.columns = [f"{prefix}{c}" for c in merged.columns]
    return pd.concat([rows.reset_index(drop=True), merged.reset_index(drop=True)], axis=1)
