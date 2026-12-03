import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from football_fixture_ai.data_pipeline.sources import _finalize  # noqa: E402


def make_league(n_seasons=2, teams=("A", "B", "C", "D"), seed=0, scheduled_last=0):
    """Double round-robin per season, one round per week, random results."""
    rng = np.random.default_rng(seed)
    rows, start = [], pd.Timestamp("2021-08-07 15:00", tz="UTC")
    for s in range(n_seasons):
        t0 = start + pd.Timedelta(days=365 * s)
        pairs = [(h, a) for h in teams for a in teams if h != a]
        for i, (h, a) in enumerate(pairs):
            rows.append({"competition": "LEAGUE", "kickoff_at": t0 + pd.Timedelta(days=7 * (i // 2) + i % 2),
                         "home_team": h, "away_team": a, "status": "FINISHED",
                         "home_goals": rng.poisson(1.5), "away_goals": rng.poisson(1.1),
                         "home_sot": rng.poisson(5), "away_sot": rng.poisson(4),
                         "source": "test", "fetched_at": pd.Timestamp("2024-01-01", tz="UTC")})
    df = _finalize(pd.DataFrame(rows))
    if scheduled_last:
        idx = df.index[-scheduled_last:]
        df.loc[idx, ["home_goals", "away_goals", "home_sot", "away_sot"]] = np.nan
        df.loc[idx, "status"] = "SCHEDULED"
    return df


@pytest.fixture
def league():
    return make_league()
