"""Model A: Elo (PRD §9).

Ratings are updated chronologically and stored as 'before match' values, so they are safe
to use as training features. 1X2 probabilities come from a multinomial logistic regression
on the Elo difference, which turns the single Elo expectation into a calibrated W/D/L split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..config import EloConfig
from ..data_pipeline.sources import FINISHED

OUTCOMES = ("H", "D", "A")


def expected_score(r_a: float, r_b: float) -> float:
    """E_A = 1 / (1 + 10^((R_B - R_A)/400))"""
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


def margin_multiplier(goal_diff: int) -> float:
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8


def compute_elo(matches: pd.DataFrame, cfg: EloConfig = EloConfig()) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return matches with elo_home_pre / elo_away_pre columns, plus current ratings.

    Only league matches are rated. Scheduled matches get the latest ratings as their
    'before match' value. Input must contain all history up to now.
    """
    df = matches[matches["competition"] == "LEAGUE"].sort_values("kickoff_at").copy()
    ratings: dict[str, float] = {}
    season_teams: dict[str, set[str]] = {}
    for s, g in df.groupby("season"):
        season_teams[s] = set(g["home_team"]) | set(g["away_team"])

    current_season = None
    home_pre, away_pre = [], []
    for row in df.itertuples(index=False):
        if row.season != current_season:
            ratings = _new_season(ratings, season_teams[row.season], cfg, first=current_season is None)
            current_season = row.season
        rh, ra = ratings[row.home_team], ratings[row.away_team]
        home_pre.append(rh)
        away_pre.append(ra)
        if row.status != FINISHED or pd.isna(row.home_goals):
            continue
        e_home = expected_score(rh + cfg.home_advantage, ra)
        gd = int(row.home_goals - row.away_goals)
        s_home = 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0
        mult = margin_multiplier(gd) if cfg.goal_diff_multiplier else 1.0
        delta = cfg.k * mult * (s_home - e_home)
        ratings[row.home_team] = rh + delta
        ratings[row.away_team] = ra - delta
    df["elo_home_pre"] = home_pre
    df["elo_away_pre"] = away_pre
    return df, ratings


def _new_season(ratings: dict[str, float], teams: set[str], cfg: EloConfig, first: bool) -> dict[str, float]:
    if first:
        return {t: cfg.initial_rating for t in teams}
    mean = float(np.mean(list(ratings.values())))
    new = {}
    for t in teams:
        if t in ratings:
            new[t] = ratings[t] + cfg.season_regression * (mean - ratings[t])
        else:  # promoted club: no top-flight rating, start below the league mean
            new[t] = mean + cfg.promoted_rating_offset
    return new


def outcome_label(home_goals: float, away_goals: float) -> str:
    return "H" if home_goals > away_goals else "D" if home_goals == away_goals else "A"


class EloProbabilityModel:
    """Maps Elo difference (incl. home advantage) to calibrated P(H), P(D), P(A)."""

    def __init__(self, home_advantage: float):
        self.home_advantage = home_advantage
        self.clf = LogisticRegression(C=10.0, max_iter=1000)

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return ((df["elo_home_pre"] + self.home_advantage - df["elo_away_pre"]) / 400.0).to_numpy()[:, None]

    def fit(self, df: pd.DataFrame) -> "EloProbabilityModel":
        y = [outcome_label(h, a) for h, a in zip(df["home_goals"], df["away_goals"])]
        self.clf.fit(self._x(df), y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Columns ordered as OUTCOMES (H, D, A)."""
        p = self.clf.predict_proba(self._x(df))
        order = [list(self.clf.classes_).index(o) for o in OUTCOMES]
        return p[:, order]

