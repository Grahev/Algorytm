import pandas as pd
import pytest

from football_fixture_ai.config import EloConfig
from football_fixture_ai.models.elo_model import EloProbabilityModel, compute_elo, expected_score, margin_multiplier
from tests.conftest import make_league


def test_expected_score_symmetry_and_values():
    assert expected_score(1500, 1500) == pytest.approx(0.5)
    assert expected_score(1600, 1500) + expected_score(1500, 1600) == pytest.approx(1.0)
    assert expected_score(1900, 1500) == pytest.approx(1 / (1 + 10 ** (-1)))


def test_margin_multiplier():
    assert margin_multiplier(0) == margin_multiplier(1) == 1.0
    assert margin_multiplier(-2) == 1.5
    assert margin_multiplier(4) == pytest.approx(15 / 8)


def test_rating_update_is_zero_sum_and_uses_pre_match_values():
    df = make_league(n_seasons=1)
    rated, ratings = compute_elo(df, EloConfig(season_regression=0))
    first = rated.iloc[0]
    assert first.elo_home_pre == first.elo_away_pre == 1500  # nothing known before the first match
    assert sum(ratings.values()) == pytest.approx(1500 * len(ratings))


def test_winner_gains_rating():
    df = make_league(n_seasons=1).iloc[:1].copy()
    df[["home_goals", "away_goals"]] = [3, 0]
    _, ratings = compute_elo(df, EloConfig())
    assert ratings[df.home_team.iloc[0]] > 1500 > ratings[df.away_team.iloc[0]]


def test_scheduled_match_does_not_change_ratings():
    df = make_league(n_seasons=1, scheduled_last=1)
    _, with_sched = compute_elo(df)
    _, without = compute_elo(df.iloc[:-1])
    assert with_sched == without


def test_promoted_team_starts_below_mean():
    s1 = make_league(n_seasons=1, teams=("A", "B", "C"))
    s2 = make_league(n_seasons=2, teams=("A", "B", "N"))
    s2 = s2[s2.season != s2.season.min()]
    rated, _ = compute_elo(pd.concat([s1, s2]), EloConfig(promoted_rating_offset=-75))
    first_n = rated[(rated.home_team == "N") | (rated.away_team == "N")].iloc[0]
    n_rating = first_n.elo_home_pre if first_n.home_team == "N" else first_n.elo_away_pre
    assert n_rating == pytest.approx(1500 - 75)


def test_elo_probability_model_valid():
    df, _ = compute_elo(make_league(n_seasons=3))
    p = EloProbabilityModel(60).fit(df).predict_proba(df)
    assert (p >= 0).all() and p.sum(axis=1) == pytest.approx(1.0)
