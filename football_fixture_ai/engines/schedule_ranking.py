"""Builds the 30-day outputs: match predictions, team rankings and simulations (PRD §12–16)."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..config import CONFIG, Config
from ..data_pipeline.sources import FINISHED, POSTPONED
from .expected_points import expected_points
from .fixture_difficulty import congestion_stats, difficulty_band, match_difficulty, schedule_fdr
from .monte_carlo import distribution, simulate_points, summarize

MATCH_INFO = ["match_id", "kickoff_at", "home_team", "away_team", "season", "data_quality",
              "elo_home_pre", "elo_away_pre", "home_rest_days", "away_rest_days",
              "home_matches_last_7d", "away_matches_last_7d", "home_points_ewm", "away_points_ewm"]


def upcoming_league(features: pd.DataFrame, now: pd.Timestamp, days: int) -> pd.DataFrame:
    end = now + pd.Timedelta(days=days)
    m = (features["status"] != FINISHED) & (features["status"] != POSTPONED) & \
        (features["kickoff_at"] >= now) & (features["kickoff_at"] < end)
    return features[m].sort_values("kickoff_at")


def predict_window(features: pd.DataFrame, predictor, now: pd.Timestamp, days: int) -> pd.DataFrame:
    up = upcoming_league(features, now, days)
    if up.empty:
        return pd.DataFrame(columns=MATCH_INFO + ["p_home_win", "p_draw", "p_away_win"])
    pred = predictor.predict(up)
    out = up[MATCH_INFO].reset_index(drop=True).merge(pred, on="match_id")
    out["ep_home"] = expected_points(out["p_home_win"], out["p_draw"])
    out["ep_away"] = expected_points(out["p_away_win"], out["p_draw"])
    out["difficulty_home"] = match_difficulty(out["ep_home"])
    out["difficulty_away"] = match_difficulty(out["ep_away"])
    return out


def team_perspective(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per (team, match) with that team's own win/draw/loss and difficulty."""
    if pred.empty:
        return pd.DataFrame(columns=["team", "opponent", "venue", "kickoff_at", "match_id", "p_win", "p_draw",
                                     "p_loss", "ep", "difficulty", "rest_days", "xg_for", "xg_against"])
    h = pd.DataFrame({"team": pred["home_team"], "opponent": pred["away_team"], "venue": "H",
                      "p_win": pred["p_home_win"], "p_loss": pred["p_away_win"], "ep": pred["ep_home"],
                      "difficulty": pred["difficulty_home"], "rest_days": pred["home_rest_days"],
                      "xg_for": pred["expected_home_goals"], "xg_against": pred["expected_away_goals"]})
    a = pd.DataFrame({"team": pred["away_team"], "opponent": pred["home_team"], "venue": "A",
                      "p_win": pred["p_away_win"], "p_loss": pred["p_home_win"], "ep": pred["ep_away"],
                      "difficulty": pred["difficulty_away"], "rest_days": pred["away_rest_days"],
                      "xg_for": pred["expected_away_goals"], "xg_against": pred["expected_home_goals"]})
    for d in (h, a):
        d["kickoff_at"] = pred["kickoff_at"]
        d["match_id"] = pred["match_id"]
        d["p_draw"] = pred["p_draw"]
        d["data_quality"] = pred["data_quality"]
    tp = pd.concat([h, a], ignore_index=True).sort_values(["team", "kickoff_at"])
    tp["band"] = tp["difficulty"].map(difficulty_band)
    return tp.reset_index(drop=True)


def team_strength_0_100(ratings: dict[str, float], teams: list[str]) -> dict[str, float]:
    """Elo rescaled to 0–100 within the current league (min–max). Experimental."""
    r = np.array([ratings.get(t, np.nan) for t in teams], dtype=float)
    lo, hi = np.nanmin(r), np.nanmax(r)
    return {t: float(100 * (v - lo) / (hi - lo)) if hi > lo else 50.0 for t, v in zip(teams, r)}


def build_rankings(features: pd.DataFrame, matches: pd.DataFrame, predictor, ratings: dict[str, float],
                   now: pd.Timestamp | None = None, cfg: Config = CONFIG, seed: int | None = None) -> dict:
    now = now or pd.Timestamp.now(tz="UTC")
    pred = predict_window(features, predictor, now, cfg.window_days)
    tp = team_perspective(pred)

    current_season = features.loc[features["kickoff_at"] <= now + pd.Timedelta(days=cfg.window_days), "season"].max()
    league = features[features["season"] == current_season]
    teams = sorted(set(league["home_team"]) | set(league["away_team"]))
    strength = team_strength_0_100(ratings, teams)

    end = now + pd.Timedelta(days=cfg.window_days)
    all_comps = matches[(matches["kickoff_at"] >= now) & (matches["kickoff_at"] < end) & (matches["status"] != POSTPONED)]

    rows, sims = [], {}
    rng_seed = seed if seed is not None else cfg.random_seed
    for i, team in enumerate(teams):
        g = tp[tp["team"] == team]
        fdr = schedule_fdr(g["kickoff_at"], g["difficulty"], cfg.fdr_avg_weight, cfg.fdr_peak_weight,
                           cfg.peak_window_days)
        pts = simulate_points(g[["p_win", "p_draw", "p_loss"]].to_numpy(), cfg.n_simulations,
                              None if rng_seed is None else rng_seed + i)
        n = fdr["match_count"]
        ep_sum = float(g["ep"].sum())
        summ = summarize(pts, thresholds=list(range(0, 3 * n + 1, 3)) if n else [])
        sims[team] = {"summary": summ, "distribution": distribution(pts)}
        team_kicks = all_comps.loc[(all_comps["home_team"] == team) | (all_comps["away_team"] == team), "kickoff_at"]
        cong = congestion_stats(team_kicks)
        rows.append({
            "team": team, **fdr,
            "expected_points": ep_sum if n else None,
            "ep_per_match": ep_sum / n if n else None,
            "sim_mean": summ["mean"] if n else None,
            "sim_p10": summ["p10"] if n else None, "sim_p50": summ["p50"] if n else None,
            "sim_p90": summ["p90"] if n else None,
            "all_comp_matches": int(len(team_kicks)), **cong,
            "elo": ratings.get(team), "team_strength": strength.get(team),
            "schedule_pressure": fdr["fdr"] * (1 - strength[team] / 100) if fdr["fdr"] is not None else None,
        })
    rankings = pd.DataFrame(rows).sort_values("fdr", ascending=False, na_position="last").reset_index(drop=True)
    rankings.insert(0, "rank", np.where(rankings["fdr"].notna(), np.arange(1, len(rankings) + 1), np.nan))
    calculated_at = datetime.now(timezone.utc).isoformat()
    for df in (rankings, pred, tp):
        df["model_version"] = predictor.version
        df["calculated_at"] = calculated_at
    rankings["period_start"], rankings["period_end"] = now.isoformat(), end.isoformat()
    return {"rankings": rankings, "predictions": pred, "team_matches": tp, "simulations": sims,
            "period_start": now, "period_end": end, "calculated_at": calculated_at}
