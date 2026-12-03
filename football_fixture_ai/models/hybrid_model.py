"""Hybrid prediction (PRD §11): P = α·P_Elo + (1-α)·P_ML, α tuned on validation log loss."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..evaluation.metrics import log_loss_1x2


def blend(p_elo: np.ndarray, p_ml: np.ndarray, alpha: float) -> np.ndarray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    p = alpha * np.asarray(p_elo) + (1.0 - alpha) * np.asarray(p_ml)
    return p / p.sum(axis=1, keepdims=True)


def tune_alpha(p_elo: np.ndarray, p_ml: np.ndarray, y: np.ndarray, step: float = 0.05) -> tuple[float, dict]:
    """Grid-search α on a validation set. Returns (best α, {α: log loss})."""
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    scores = {float(a): log_loss_1x2(blend(p_elo, p_ml, a), y) for a in grid}
    best = min(scores, key=scores.get)
    return best, scores


class ProbabilityCalibrator:
    """Multinomial (vector-scaling) calibration on log-probabilities. Used only when validation
    shows it helps — see models/training.py."""

    def __init__(self):
        self.clf = LogisticRegression(C=1.0, max_iter=1000)

    def fit(self, p: np.ndarray, y: np.ndarray) -> "ProbabilityCalibrator":
        self.clf.fit(np.log(np.clip(p, 1e-6, 1)), y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        out = self.clf.predict_proba(np.log(np.clip(p, 1e-6, 1)))
        order = [list(self.clf.classes_).index(k) for k in (0, 1, 2)]
        return out[:, order]
