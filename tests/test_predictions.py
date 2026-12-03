import numpy as np
import pytest

from football_fixture_ai.evaluation.metrics import brier_1x2, log_loss_1x2
from football_fixture_ai.features.feature_builder import build_match_features
from football_fixture_ai.models.goal_model import GoalModel, outcome_probs
from football_fixture_ai.models.hybrid_model import blend, tune_alpha
from tests.conftest import make_league


def test_outcome_probs_sum_to_one_and_favour_stronger_side():
    p = outcome_probs(np.array([2.5, 1.0, 0.5]), np.array([0.5, 1.0, 2.5]))
    assert p.sum(axis=1) == pytest.approx(1.0)
    assert (p >= 0).all()
    assert p[0, 0] > p[0, 2] and p[2, 2] > p[2, 0]
    assert p[1, 0] == pytest.approx(p[1, 2])  # equal strength → symmetric


def test_blend_valid_and_bounds():
    a = np.array([[0.5, 0.3, 0.2]])
    b = np.array([[0.2, 0.3, 0.5]])
    assert blend(a, b, 1.0) == pytest.approx(a)
    assert blend(a, b, 0.0) == pytest.approx(b)
    assert blend(a, b, 0.35).sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        blend(a, b, 1.5)


def test_tune_alpha_picks_better_model():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 300)
    good = np.full((300, 3), 0.1)
    good[np.arange(300), y] = 0.8
    bad = np.full((300, 3), 1 / 3)
    alpha, _ = tune_alpha(good, bad, y)
    assert alpha == 1.0


def test_metrics_known_values():
    y = np.array([0, 2])
    p = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    assert log_loss_1x2(p, y) == pytest.approx(0, abs=1e-9)
    assert brier_1x2(p, y) == pytest.approx(0)
    assert brier_1x2(np.full((2, 3), 1 / 3), y) == pytest.approx(2 / 3)


def test_goal_models_produce_valid_probabilities_with_missing_xg():
    feats, _ = build_match_features(make_league(n_seasons=3, scheduled_last=2))
    fin = feats[feats.status == "FINISHED"]
    for kind in ("poisson", "gbm"):
        m = GoalModel(kind).fit(fin)
        p = m.predict_proba(feats)
        assert np.isfinite(p).all() and (p >= 0).all()
        assert p.sum(axis=1) == pytest.approx(1.0)
