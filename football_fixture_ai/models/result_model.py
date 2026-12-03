"""Direct W/D/L classifier (multinomial logistic regression) — a benchmark for the goal models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..features.feature_builder import match_feature_columns
from .elo_model import OUTCOMES, outcome_label


class ResultModel:
    def __init__(self):
        self.model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                   StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        self.columns: list[str] | None = None

    def fit(self, df: pd.DataFrame) -> "ResultModel":
        self.columns = [c for c in match_feature_columns() if df[c].notna().any()]
        y = [outcome_label(h, a) for h, a in zip(df["home_goals"], df["away_goals"])]
        self.model.fit(df[self.columns], y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(df[self.columns])
        classes = list(self.model.classes_)
        return p[:, [classes.index(o) for o in OUTCOMES]]
