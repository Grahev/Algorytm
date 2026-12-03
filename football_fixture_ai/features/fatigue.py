"""Rest and congestion (PRD §8.3), counted across all competitions we have data for.

Known future fixtures may be used: the schedule is public before kickoff, so it is not leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data_pipeline.sources import POSTPONED

REST_CAP_DAYS = 14  # season openers / international breaks are capped so they don't dominate


def fatigue_features(long: pd.DataFrame) -> pd.DataFrame:
    """Per (match_id, team): rest_days, matches_last_7d, matches_last_14d, fatigue."""
    sched = long[long["status"] != POSTPONED].sort_values(["team", "kickoff_at"])
    out = []
    for team, g in sched.groupby("team", sort=False):
        k = g["kickoff_at"].dt.tz_convert(None).to_numpy()
        days = (k.astype("datetime64[D]") - np.roll(k, 1).astype("datetime64[D]")).astype(int)
        rest = np.where(np.arange(len(k)) == 0, REST_CAP_DAYS, np.minimum(days - 1, REST_CAP_DAYS)).astype(float)
        last7 = [int(((k < k[i]) & (k >= k[i] - np.timedelta64(7, "D"))).sum()) for i in range(len(k))]
        last14 = [int(((k < k[i]) & (k >= k[i] - np.timedelta64(14, "D"))).sum()) for i in range(len(k))]
        out.append(pd.DataFrame({"match_id": g["match_id"].to_numpy(), "team": team, "rest_days": rest,
                                 "matches_last_7d": last7, "matches_last_14d": last14}))
    f = pd.concat(out, ignore_index=True)
    f["fatigue"] = np.maximum(0.0, 5.0 - f["rest_days"])
    return f
