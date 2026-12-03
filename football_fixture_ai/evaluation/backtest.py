"""Schedule backtest (PRD §22, 'Test rankingu terminarza').

For each as-of date in the test season:
  1. hide every result after that date (Elo, form and features see only what was known then);
  2. predict the next 30 days with a model trained on seasons before the test season;
  3. once the window has passed, compare expected points with points actually won.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, CONFIG, Config
from ..data_pipeline.sources import FINISHED, SCHEDULED
from ..engines.schedule_ranking import predict_window, team_perspective
from ..engines.fixture_difficulty import schedule_fdr
from ..features.feature_builder import build_match_features
from ..models.training import Predictor, finished
from .metrics import mae, rmse


def mask_after(matches: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    m = matches.copy()
    future = m["kickoff_at"] >= as_of
    m.loc[future, ["home_goals", "away_goals", "home_sot", "away_sot", "home_shots", "away_shots",
                   "home_xg", "away_xg"]] = np.nan
    m.loc[future, "status"] = SCHEDULED
    return m


def actual_points(matches: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    w = matches[(matches["competition"] == "LEAGUE") & (matches["status"] == FINISHED)
                & (matches["kickoff_at"] >= start) & (matches["kickoff_at"] < end)]
    hp = np.select([w["home_goals"] > w["away_goals"], w["home_goals"] == w["away_goals"]], [3, 1], 0)
    rows = pd.concat([pd.DataFrame({"team": w["home_team"], "points": hp}),
                      pd.DataFrame({"team": w["away_team"], "points": np.select([hp == 0, hp == 1], [3, 1], 0)})])
    return rows.groupby("team").agg(actual_points=("points", "sum"), actual_matches=("points", "size")).reset_index()


def run_backtest(matches: pd.DataFrame, report: dict, cfg: Config = CONFIG, step_days: int = 7) -> dict:
    split = report["split"]
    choice = (report["alpha_elo"], report["ml_kind"], report["default_model"])
    feats_all, _ = build_match_features(matches, cfg)
    fin = finished(feats_all)
    train = fin[fin["season"].isin(split["train"] + split["validation"])]
    default_key = "ml" if choice[2] == choice[1] else choice[2]
    predictor = Predictor(cfg, choice[0], choice[1], False, default_key).fit(train)
    predictor.version = "backtest"

    test = matches[(matches["season"].isin(split["test"])) & (matches["competition"] == "LEAGUE")]
    first, last = test["kickoff_at"].min().normalize(), test["kickoff_at"].max()
    dates = pd.date_range(first, last - pd.Timedelta(days=cfg.window_days), freq=f"{step_days}D")

    rows = []
    for as_of in dates:
        feats, _ = build_match_features(mask_after(matches, as_of), cfg)
        tp = team_perspective(predict_window(feats, predictor, as_of, cfg.window_days))
        for team, g in tp.groupby("team"):
            f = schedule_fdr(g["kickoff_at"], g["difficulty"], cfg.fdr_avg_weight, cfg.fdr_peak_weight)
            rows.append({"as_of": as_of, "team": team, "expected_points": g["ep"].sum(),
                         "fdr": f["fdr"], "match_count": f["match_count"]})
    res = pd.DataFrame(rows).merge(_actual_for(matches, rows, cfg), on=["as_of", "team"], how="left")
    # matches postponed out of the window have no actual result; compare like-for-like only
    res = res[res["actual_matches"] == res["match_count"]]
    res["error"] = res["expected_points"] - res["actual_points"]
    res["fdr_band"] = pd.cut(res["fdr"], [0, 40, 50, 60, 70, 100], labels=["<40", "40-50", "50-60", "60-70", "70+"])

    summary = {
        "n_team_windows": int(len(res)), "n_as_of_dates": int(len(dates)),
        "mae_points": mae(res["expected_points"], res["actual_points"]),
        "rmse_points": rmse(res["expected_points"], res["actual_points"]),
        "mean_bias": float(res["error"].mean()),
        "fdr_vs_ppg_corr": float(res["fdr"].corr(res["actual_points"] / res["match_count"])),
        "baseline_mae_league_avg": mae(res["match_count"] * _league_ppg(train), res["actual_points"]),
    }
    by = {
        "by_team": _err_group(res, "team"),
        "by_match_count": _err_group(res, "match_count"),
        "by_fdr_band": _err_group(res, "fdr_band"),
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(ARTIFACTS_DIR / "backtest_windows.csv", index=False)
    return {"summary": summary, **by}


def _actual_for(matches, rows, cfg):
    out = []
    for as_of in sorted({r["as_of"] for r in rows}):
        a = actual_points(matches, as_of, as_of + pd.Timedelta(days=cfg.window_days))
        a["as_of"] = as_of
        out.append(a)
    return pd.concat(out, ignore_index=True)


def _league_ppg(train: pd.DataFrame) -> float:
    draws = (train["home_goals"] == train["away_goals"]).mean()
    return float(3 * (1 - draws) / 2 + draws)  # average points per team per match


def _err_group(res: pd.DataFrame, col: str) -> list[dict]:
    g = res.groupby(col, observed=True).agg(
        n=("error", "size"), mae=("error", lambda e: float(np.mean(np.abs(e)))), bias=("error", "mean"),
        expected=("expected_points", "mean"), actual=("actual_points", "mean")).reset_index()
    g[col] = g[col].astype(str)
    return g.round(3).to_dict("records")
