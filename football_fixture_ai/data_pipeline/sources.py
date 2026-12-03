"""Data source adapters. Each returns matches in the normalized schema (MATCH_COLUMNS).

Business logic never talks to a provider directly, so a provider can be swapped by
adding an adapter here.

Sources:
- FootballDataCoUk: free CSVs (results + shots + near-term fixtures). No xG. No key needed.
- FootballDataOrg: REST API v4 (fixtures for the full window, cup games). Needs
  FOOTBALL_DATA_API_KEY (free tier). Check its terms of use before production use.
"""
from __future__ import annotations

import io
import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from ..config import RAW_DIR
from .team_names import canonical

log = logging.getLogger(__name__)

MATCH_COLUMNS = [
    "match_id", "competition", "season", "kickoff_at", "home_team", "away_team", "status",
    "home_goals", "away_goals", "home_xg", "away_xg",
    "home_shots", "away_shots", "home_sot", "away_sot",
    "source", "fetched_at",
]

FINISHED = "FINISHED"
SCHEDULED = "SCHEDULED"
POSTPONED = "POSTPONED"


def season_code(ts: pd.Timestamp) -> str:
    """'2627' for the 2026/27 season (seasons start in July)."""
    start = ts.year if ts.month >= 7 else ts.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def make_match_id(competition: str, season: str, home: str, away: str, kickoff: pd.Timestamp) -> str:
    # League pairings are unique per season, so the id survives rescheduling.
    # Cup ties are not, so they include the date.
    if competition == "LEAGUE":
        return f"{season}_{home}_{away}".replace(" ", "_")
    return f"{competition}_{kickoff:%Y%m%d}_{home}_{away}".replace(" ", "_")


def _save_raw(name: str, content: str | bytes) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RAW_DIR / f"{stamp}_{name}"
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


class FootballDataCoUk:
    BASE = "https://www.football-data.co.uk"
    name = "football-data.co.uk"

    def __init__(self, league_code: str, tz: str, session: requests.Session | None = None):
        self.league_code = league_code
        self.tz = tz
        self.http = session or requests.Session()

    def _get_csv(self, url: str, raw_name: str) -> pd.DataFrame:
        resp = self.http.get(url, timeout=30)
        resp.raise_for_status()
        _save_raw(raw_name, resp.content)
        return pd.read_csv(io.BytesIO(resp.content), encoding="utf-8-sig", on_bad_lines="skip")

    def results(self, season: str) -> tuple[pd.DataFrame, list[str]]:
        df = self._get_csv(f"{self.BASE}/mmz4281/{season}/{self.league_code}.csv",
                           f"fdcouk_{self.league_code}_{season}.csv")
        return self.normalize(df, status=FINISHED)

    def fixtures(self) -> tuple[pd.DataFrame, list[str]]:
        df = self._get_csv(f"{self.BASE}/fixtures.csv", "fdcouk_fixtures.csv")
        df = df[df["Div"] == self.league_code]
        return self.normalize(df, status=SCHEDULED)

    def normalize(self, df: pd.DataFrame, status: str) -> tuple[pd.DataFrame, list[str]]:
        warnings: list[str] = []
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "Date"])
        time = df["Time"].fillna("15:00") if "Time" in df else "15:00"
        local = pd.to_datetime(df["Date"] + " " + time, dayfirst=True, errors="coerce")
        bad = local.isna().sum()
        if bad:
            warnings.append(f"{self.name}: {bad} rows with unparseable dates dropped")
        kickoff = local.dt.tz_localize(self.tz, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")

        def col(name):
            return pd.to_numeric(df[name], errors="coerce") if name in df else pd.Series(pd.NA, index=df.index)

        out = pd.DataFrame({
            "competition": "LEAGUE",
            "kickoff_at": kickoff,
            "home_team": df["HomeTeam"].map(canonical),
            "away_team": df["AwayTeam"].map(canonical),
            "status": status,
            "home_goals": col("FTHG"), "away_goals": col("FTAG"),
            "home_xg": float("nan"), "away_xg": float("nan"),
            "home_shots": col("HS"), "away_shots": col("AS"),
            "home_sot": col("HST"), "away_sot": col("AST"),
            "source": self.name,
            "fetched_at": pd.Timestamp.now(tz="UTC"),
        })
        unknown = set(df.loc[out["home_team"].isna(), "HomeTeam"]) | set(df.loc[out["away_team"].isna(), "AwayTeam"])
        if unknown:
            warnings.append(f"{self.name}: unknown team names {sorted(unknown)} — add to team_names.ALIASES")
        out = out.dropna(subset=["kickoff_at", "home_team", "away_team"])
        return _finalize(out), warnings


class FootballDataOrg:
    BASE = "https://api.football-data.org/v4"
    name = "football-data.org"
    _STATUS = {"FINISHED": FINISHED, "AWARDED": FINISHED, "SCHEDULED": SCHEDULED, "TIMED": SCHEDULED,
               "POSTPONED": POSTPONED, "SUSPENDED": POSTPONED, "CANCELLED": POSTPONED,
               "IN_PLAY": SCHEDULED, "PAUSED": SCHEDULED}

    def __init__(self, api_key: str, session: requests.Session | None = None):
        self.http = session or requests.Session()
        self.http.headers["X-Auth-Token"] = api_key

    def matches(self, competition_code: str, start: date, end: date, league_code: str) -> tuple[pd.DataFrame, list[str]]:
        resp = self.http.get(f"{self.BASE}/competitions/{competition_code}/matches",
                             params={"dateFrom": start.isoformat(), "dateTo": end.isoformat()}, timeout=30)
        resp.raise_for_status()
        _save_raw(f"fdorg_{competition_code}_{start}_{end}.json", resp.content)
        return self.normalize(resp.json(), is_league=(competition_code == league_code), comp=competition_code)

    def normalize(self, payload: dict, is_league: bool, comp: str) -> tuple[pd.DataFrame, list[str]]:
        rows, unknown = [], set()
        for m in payload.get("matches", []):
            home, away = canonical(m["homeTeam"]["name"] or ""), canonical(m["awayTeam"]["name"] or "")
            if is_league and (home is None or away is None):
                unknown |= {n for n, c in ((m["homeTeam"]["name"], home), (m["awayTeam"]["name"], away)) if c is None}
                continue
            if not is_league and home is None and away is None:
                continue  # cup tie not involving our league's teams
            ft = (m.get("score") or {}).get("fullTime") or {}
            rows.append({
                "competition": "LEAGUE" if is_league else comp,
                "kickoff_at": pd.Timestamp(m["utcDate"]),
                "home_team": home or m["homeTeam"]["name"],
                "away_team": away or m["awayTeam"]["name"],
                "status": self._STATUS.get(m["status"], SCHEDULED),
                "home_goals": ft.get("home"), "away_goals": ft.get("away"),
                "source": self.name, "fetched_at": pd.Timestamp.now(tz="UTC"),
            })
        warnings = [f"{self.name}: unknown team names {sorted(unknown)}"] if unknown else []
        return _finalize(pd.DataFrame(rows)), warnings


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=MATCH_COLUMNS)
    df = df.copy()
    df["kickoff_at"] = pd.to_datetime(df["kickoff_at"], utc=True)
    df["season"] = df["kickoff_at"].map(season_code)
    df["match_id"] = [make_match_id(c, s, h, a, k) for c, s, h, a, k in
                      zip(df["competition"], df["season"], df["home_team"], df["away_team"], df["kickoff_at"])]
    for c in MATCH_COLUMNS:
        if c not in df:
            df[c] = float("nan")
    return df[MATCH_COLUMNS]


def window_dates(today: date, days: int) -> tuple[date, date]:
    return today, today + timedelta(days=days)
