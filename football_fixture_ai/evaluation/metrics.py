"""Probability and points metrics (PRD §22). y is encoded 0=H, 1=D, 2=A."""
from __future__ import annotations

import numpy as np
import pandas as pd

OUTCOME_INDEX = {"H": 0, "D": 1, "A": 2}


def encode(labels) -> np.ndarray:
    return np.array([OUTCOME_INDEX[l] for l in labels])


def log_loss_1x2(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(p), 1e-12, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def brier_1x2(p: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(3)[y]
    return float(np.mean(np.sum((np.asarray(p) - onehot) ** 2, axis=1)))


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed frequency per outcome and probability bin."""
    rows = []
    for k, name in enumerate(("home_win", "draw", "away_win")):
        b = np.minimum((p[:, k] * bins).astype(int), bins - 1)
        for i in range(bins):
            m = b == i
            if m.sum():
                rows.append({"outcome": name, "bin": f"{i / bins:.1f}-{(i + 1) / bins:.1f}", "n": int(m.sum()),
                             "predicted": float(p[m, k].mean()), "observed": float((y[m] == k).mean())})
    return pd.DataFrame(rows)


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    t = calibration_table(p, y, bins)
    return float((t["n"] * (t["predicted"] - t["observed"]).abs()).sum() / t["n"].sum() / 3) if len(t) else float("nan")


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
