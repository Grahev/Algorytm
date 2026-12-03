"""Model B: expected goals per side → 1X2 via a Poisson score matrix (PRD §10).

Two learners share one interface:
- "poisson": Poisson GLM, the benchmark
- "gbm":     gradient-boosted trees with a Poisson loss (sklearn HistGradientBoosting — the same
             model family as CatBoost/XGBoost, without the extra dependency)

Each match yields two rows (home side, away side) so one model predicts both teams' goals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..features.feature_builder import TEAM_FEATURES

MAX_GOALS = 10


def perspective_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(home-perspective X, away-perspective X) with columns own_*, opp_*, elo_*, is_home."""
    def side(own: str, opp: str, is_home: int) -> pd.DataFrame:
        x = pd.DataFrame({f"own_{c}": df[f"{own}_{c}"].to_numpy() for c in TEAM_FEATURES})
        for c in TEAM_FEATURES:
            x[f"opp_{c}"] = df[f"{opp}_{c}"].to_numpy()
        x["elo_own"] = df[f"elo_{own}_pre"].to_numpy()
        x["elo_opp"] = df[f"elo_{opp}_pre"].to_numpy()
        x["elo_diff"] = x["elo_own"] - x["elo_opp"]
        x["is_home"] = is_home
        return x
    return side("home", "away", 1), side("away", "home", 0)


class GoalModel:
    def __init__(self, kind: str = "poisson", random_state: int = 0):
        self.kind = kind
        if kind == "poisson":
            self.model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                       StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=1000))
        elif kind == "gbm":
            self.model = HistGradientBoostingRegressor(
                loss="poisson", learning_rate=0.04, max_iter=300, max_depth=3, min_samples_leaf=40,
                l2_regularization=1.0, random_state=random_state)
        else:
            raise ValueError(kind)
        self.columns: list[str] | None = None

    def fit(self, df: pd.DataFrame) -> "GoalModel":
        xh, xa = perspective_frame(df)
        x = pd.concat([xh, xa], ignore_index=True)
        self.columns = [c for c in x.columns if x[c].notna().any()]
        y = np.concatenate([df["home_goals"].to_numpy(float), df["away_goals"].to_numpy(float)])
        self.model.fit(x[self.columns], y)
        return self

    def expected_goals(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        xh, xa = perspective_frame(df)
        lam_h = np.clip(self.model.predict(xh[self.columns]), 0.05, 6.0)
        lam_a = np.clip(self.model.predict(xa[self.columns]), 0.05, 6.0)
        return lam_h, lam_a

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        lam_h, lam_a = self.expected_goals(df)
        return outcome_probs(lam_h, lam_a)


def outcome_probs(lam_h: np.ndarray, lam_a: np.ndarray, max_goals: int = MAX_GOALS) -> np.ndarray:
    """P(H), P(D), P(A) from independent Poisson goal counts, renormalized over 0..max_goals."""
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], np.asarray(lam_h)[:, None])
    pa = poisson.pmf(g[None, :], np.asarray(lam_a)[:, None])
    m = ph[:, :, None] * pa[:, None, :]           # [n, home_goals, away_goals]
    home = np.tril(np.ones((max_goals + 1,) * 2), -1)  # i > j
    p = np.stack([(m * home).sum((1, 2)),
                  np.trace(m, axis1=1, axis2=2),
                  (m * home.T).sum((1, 2))], axis=1)
    return p / p.sum(axis=1, keepdims=True)
