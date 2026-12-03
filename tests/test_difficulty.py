import pandas as pd
import pytest

from football_fixture_ai.engines.expected_points import expected_points, match_expected_points
from football_fixture_ai.engines.fixture_difficulty import (congestion_stats, difficulty_band, match_difficulty,
                                                            peak_window, schedule_fdr)


def test_prd_example():
    ep = expected_points(0.30, 0.25)
    assert ep == pytest.approx(1.15)
    assert match_difficulty(ep) == pytest.approx(61.67, abs=0.01)


def test_bounds():
    assert match_difficulty(expected_points(1, 0)) == 0
    assert match_difficulty(expected_points(0, 0)) == 100


def test_each_side_uses_own_probabilities():
    h, a = match_expected_points(0.5, 0.3, 0.2)
    assert (h, a) == pytest.approx((1.8, 0.9))


@pytest.mark.parametrize("d,band", [(0, "Very easy"), (19.9, "Very easy"), (20, "Easy"), (59.9, "Medium"),
                                    (60, "Hard"), (80, "Very hard"), (100, "Very hard")])
def test_bands(d, band):
    assert difficulty_band(d) == band


def test_peak_uses_dates_not_records():
    # two hard games 3 days apart, then an easy one 20 days later
    k = pd.to_datetime(["2026-01-01", "2026-01-04", "2026-01-24"], utc=True)
    assert peak_window(k, [80, 70, 10]) == pytest.approx(75)
    # same difficulties but spread out: the best window holds a single match
    k2 = pd.to_datetime(["2026-01-01", "2026-01-10", "2026-01-24"], utc=True)
    assert peak_window(k2, [80, 70, 10]) == pytest.approx(80)


def test_window_is_seven_calendar_days():
    k = pd.to_datetime(["2026-01-01", "2026-01-08"], utc=True)  # exactly 7 days → separate windows
    assert peak_window(k, [90, 10]) == pytest.approx(90)


def test_fdr_formula():
    k = pd.to_datetime(["2026-01-01", "2026-01-04", "2026-01-24"], utc=True)
    r = schedule_fdr(k, [80, 70, 10], 0.65, 0.35)
    assert r["avg_difficulty"] == pytest.approx(160 / 3)
    assert r["fdr"] == pytest.approx(0.65 * 160 / 3 + 0.35 * 75)
    assert r["match_count"] == 3


def test_no_matches_is_null_not_zero():
    r = schedule_fdr([], [])
    assert r["fdr"] is None and r["match_count"] == 0


def test_congestion():
    k = pd.to_datetime(["2026-01-01 15:00", "2026-01-04 20:00", "2026-01-07 15:00", "2026-01-20 15:00"], utc=True)
    c = congestion_stats(k)
    assert c["max_matches_7d"] == 3 and c["max_matches_14d"] == 3
    assert c["min_gap_days"] == pytest.approx(2.79, abs=0.01)
