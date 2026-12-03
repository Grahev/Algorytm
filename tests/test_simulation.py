import numpy as np
import pytest

from football_fixture_ai.engines.monte_carlo import distribution, simulate_points, summarize


def test_reproducible_with_seed():
    p = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    assert (simulate_points(p, 1000, seed=42) == simulate_points(p, 1000, seed=42)).all()


def test_deterministic_outcomes():
    assert (simulate_points(np.array([[1, 0, 0]] * 4), 100, seed=0) == 12).all()
    assert (simulate_points(np.array([[0, 1, 0]] * 4), 100, seed=0) == 4).all()
    assert (simulate_points(np.array([[0, 0, 1]] * 4), 100, seed=0) == 0).all()


def test_mean_matches_expected_points():
    p = np.array([[0.5, 0.3, 0.2], [0.3, 0.3, 0.4], [0.6, 0.2, 0.2]])
    ep = (3 * p[:, 0] + p[:, 1]).sum()
    pts = simulate_points(p, 20_000, seed=1)
    assert pts.mean() == pytest.approx(ep, abs=0.05)
    s = summarize(pts, thresholds=[3, 6])
    assert s["p10"] <= s["p50"] <= s["p90"]
    assert 0 <= s["p_at_least_6"] <= s["p_at_least_3"] <= 1


def test_no_matches():
    pts = simulate_points(np.empty((0, 3)), 100, seed=0)
    assert (pts == 0).all()


def test_distribution_sums_to_one():
    d = distribution(simulate_points(np.array([[0.4, 0.3, 0.3]] * 3), 5000, seed=3))
    assert sum(d.values()) == pytest.approx(1.0)
    assert set(d) <= {0, 1, 2, 3, 4, 5, 6, 7, 9}
