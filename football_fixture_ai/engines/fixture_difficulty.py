"""Match Difficulty and schedule FDR (PRD §12–13).

Home advantage and fatigue are already inside the match probabilities, so nothing is added
here a second time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = [(20, "Very easy"), (40, "Easy"), (60, "Medium"), (80, "Hard"), (100.0001, "Very hard")]


def match_difficulty(ep):
    """Difficulty = 100·(1 − EP/3), in [0, 100]."""
    return 100.0 * (1.0 - np.asarray(ep, dtype=float) / 3.0)


def difficulty_band(d: float) -> str:
    for upper, label in BANDS:
        if d < upper:
            return label
    return BANDS[-1][1]


def peak_window(kickoffs: pd.Series, difficulties: pd.Series, window_days: int = 7) -> float | None:
    """Highest mean difficulty over any rolling window of `window_days` calendar days.

    Windows are anchored on each match date, so every distinct set of matches that can fall
    inside one window is evaluated — based on dates, not on the next N records.
    """
    if len(kickoffs) == 0:
        return None
    k = pd.to_datetime(pd.Series(kickoffs)).dt.normalize().to_numpy()
    d = np.asarray(difficulties, dtype=float)
    span = np.timedelta64(window_days, "D")
    best = -np.inf
    for start in np.unique(k):
        m = (k >= start) & (k < start + span)
        best = max(best, float(d[m].mean()))
    return best


def schedule_fdr(kickoffs, difficulties, avg_weight: float = 0.65, peak_weight: float = 0.35,
                 window_days: int = 7) -> dict:
    """FDR_30 = w_avg·AVG + w_peak·Peak_7. With no matches every value is None, never 0."""
    d = np.asarray(difficulties, dtype=float)
    if len(d) == 0:
        return {"match_count": 0, "avg_difficulty": None, "peak_7_difficulty": None, "fdr": None}
    avg = float(d.mean())
    peak = peak_window(kickoffs, d, window_days)
    return {"match_count": int(len(d)), "avg_difficulty": avg, "peak_7_difficulty": peak,
            "fdr": avg_weight * avg + peak_weight * peak}


def congestion_stats(kickoffs_all_comps) -> dict:
    """Shortest gap and max matches in any 7/14-day span (all competitions)."""
    k = np.sort(pd.to_datetime(pd.Series(kickoffs_all_comps)).dt.tz_convert(None).to_numpy())
    if len(k) == 0:
        return {"min_gap_days": None, "max_matches_7d": 0, "max_matches_14d": 0}
    gaps = np.diff(k).astype("timedelta64[h]").astype(float) / 24
    def max_in(days):
        return int(max(((k >= s) & (k < s + np.timedelta64(days, "D"))).sum() for s in k))
    return {"min_gap_days": float(gaps.min()) if len(gaps) else None,
            "max_matches_7d": max_in(7), "max_matches_14d": max_in(14)}
