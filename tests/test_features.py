import numpy as np
import pandas as pd

from football_fixture_ai.data_pipeline.sources import FootballDataCoUk
from football_fixture_ai.data_pipeline.team_names import canonical
from football_fixture_ai.data_pipeline.validation import merge_sources, validate
from football_fixture_ai.features.fatigue import fatigue_features
from football_fixture_ai.features.feature_builder import build_match_features, match_feature_columns
from football_fixture_ai.features.form import team_long
from tests.conftest import make_league


def test_no_leakage_changing_a_result_does_not_change_earlier_features():
    df = make_league(n_seasons=2)
    base, _ = build_match_features(df)
    cut = len(df) // 2
    changed = df.copy()
    changed.loc[changed.index[cut], ["home_goals", "away_goals"]] = [9, 0]
    after, _ = build_match_features(changed)
    cols = match_feature_columns()
    # the changed match itself and everything before must have identical features
    pd.testing.assert_frame_equal(base[cols].iloc[: cut + 1], after[cols].iloc[: cut + 1])
    assert not base[cols].iloc[cut + 1:].equals(after[cols].iloc[cut + 1:])


def test_scheduled_matches_get_features_without_results():
    feats, _ = build_match_features(make_league(n_seasons=2, scheduled_last=3))
    sched = feats[feats.status == "SCHEDULED"]
    assert len(sched) == 3
    assert sched["home_points_5"].notna().all() and sched["elo_home_pre"].notna().all()


def test_fatigue_counts_and_rest():
    k = pd.to_datetime(["2026-01-01 15:00", "2026-01-04 15:00", "2026-01-07 15:00"], utc=True)
    long = pd.DataFrame({"match_id": ["m1", "m2", "m3"], "team": "A", "kickoff_at": k, "status": "FINISHED"})
    f = fatigue_features(long)
    assert f["rest_days"].tolist() == [14, 2, 2]
    assert f["matches_last_7d"].tolist() == [0, 1, 2]
    assert f["fatigue"].tolist() == [0, 3, 3]


def test_points_from_team_perspective():
    long = team_long(make_league(n_seasons=1))
    fin = long.dropna(subset=["gf"])
    expected = np.select([fin.gf > fin.ga, fin.gf == fin.ga], [3, 1], 0)
    assert (fin["points"].to_numpy() == expected).all()


def test_team_name_mapping():
    assert canonical("Manchester United FC") == "Man United"
    assert canonical("AFC Bournemouth") == "Bournemouth"
    assert canonical("Brighton & Hove Albion FC") == "Brighton"
    assert canonical("Real Madrid CF") is None  # unknown → reported, not guessed


def test_csv_normalize_reports_unknown_teams_and_bad_dates():
    raw = pd.DataFrame({"Date": ["16/08/2024", "not a date", "17/08/2024"], "Time": ["20:00", "15:00", "15:00"],
                        "HomeTeam": ["Man United", "Arsenal", "Atlantis FC"], "AwayTeam": ["Fulham", "Chelsea", "Arsenal"],
                        "FTHG": [1, 2, 0], "FTAG": [0, 2, 1]})
    df, warnings = FootballDataCoUk("E0", "Europe/London").normalize(raw, status="FINISHED")
    assert len(df) == 1
    assert df.iloc[0]["kickoff_at"] == pd.Timestamp("2024-08-16 19:00", tz="UTC")  # BST → UTC
    assert any("unparseable" in w for w in warnings) and any("Atlantis" in w for w in warnings)


def test_merge_prefers_finished_record():
    df = make_league(n_seasons=1)
    sched = df.iloc[:1].copy()
    sched[["home_goals", "away_goals"]] = np.nan
    sched["status"] = "SCHEDULED"
    sched["fetched_at"] = pd.Timestamp("2030-01-01", tz="UTC")  # newer but less complete
    merged = merge_sources([df, sched])
    assert len(merged) == len(df)
    assert merged.iloc[0]["status"] == "FINISHED"


def test_validate_flags_problems():
    df = make_league(n_seasons=1)
    bad = pd.concat([df, df.iloc[:1]])
    bad.loc[bad.index[1], "home_goals"] = np.nan
    w = validate(bad, now=pd.Timestamp("2030-01-01", tz="UTC"))
    assert any("duplicate" in x for x in w)
    assert any("without a score" in x for x in w)
    assert any("no xG" in x for x in w)
