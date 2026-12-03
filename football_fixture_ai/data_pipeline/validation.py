"""Data quality checks (PRD §6). Returns human-readable warnings; never mutates silently."""
from __future__ import annotations

import pandas as pd

from .sources import FINISHED


def validate(df: pd.DataFrame, now: pd.Timestamp | None = None) -> list[str]:
    now = now or pd.Timestamp.now(tz="UTC")
    w: list[str] = []
    dup = df["match_id"].duplicated().sum()
    if dup:
        w.append(f"{dup} duplicate match_id rows")
    same = (df["home_team"] == df["away_team"]).sum()
    if same:
        w.append(f"{same} matches with identical home and away team")
    fin = df["status"] == FINISHED
    missing = (fin & (df["home_goals"].isna() | df["away_goals"].isna())).sum()
    if missing:
        w.append(f"{missing} finished matches without a score")
    future_fin = (fin & (df["kickoff_at"] > now)).sum()
    if future_fin:
        w.append(f"{future_fin} matches marked finished with a kickoff in the future")
    stale = ((df["status"] != FINISHED) & (df["kickoff_at"] < now - pd.Timedelta(days=2))
             & (df["competition"] == "LEAGUE")).sum()
    if stale:
        w.append(f"{stale} league matches in the past still not finished (postponed or missing result)")
    if df["home_xg"].isna().all():
        w.append("no xG data: models use shots/goals fallback (lower prediction quality)")
    return w


def merge_sources(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine sources; for the same match prefer a finished record, then the freshest fetch."""
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    df["_fin"] = (df["status"] == FINISHED).astype(int)
    df["_has_shots"] = df["home_shots"].notna().astype(int)
    df = df.sort_values(["_fin", "_has_shots", "fetched_at"]).drop_duplicates("match_id", keep="last")
    return df.drop(columns=["_fin", "_has_shots"]).sort_values("kickoff_at").reset_index(drop=True)
