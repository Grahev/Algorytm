"""Monte Carlo points simulation (PRD §15).

Assumption (documented limitation): match outcomes are independent given the predicted
probabilities. Parameter uncertainty and form/injury dependence are not modelled yet.
"""
from __future__ import annotations

import numpy as np

POINTS = np.array([3, 1, 0])


def simulate_points(p_wdl: np.ndarray, n_sims: int = 20_000, seed: int | None = None) -> np.ndarray:
    """p_wdl: [n_matches, 3] team-perspective (win, draw, loss). Returns total points per simulation."""
    p = np.asarray(p_wdl, dtype=float).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    if len(p) == 0:
        return np.zeros(n_sims, dtype=int)
    cum = np.cumsum(p / p.sum(axis=1, keepdims=True), axis=1)
    u = rng.random((n_sims, len(p)))
    outcome = (u[:, :, None] > cum[None, :, :2]).sum(axis=2)  # 0=W, 1=D, 2=L
    return POINTS[outcome].sum(axis=1)


def summarize(points: np.ndarray, thresholds: list[int] | None = None) -> dict:
    out = {"mean": float(points.mean()), "p10": float(np.percentile(points, 10)),
           "p50": float(np.percentile(points, 50)), "p90": float(np.percentile(points, 90))}
    for t in thresholds or []:
        out[f"p_at_least_{t}"] = float((points >= t).mean())
    return out


def distribution(points: np.ndarray) -> dict[int, float]:
    values, counts = np.unique(points, return_counts=True)
    return {int(v): float(c / len(points)) for v, c in zip(values, counts)}
