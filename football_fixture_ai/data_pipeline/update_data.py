"""Fetch → validate → store. Raw responses are kept in data/raw by the adapters."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd

from ..config import CONFIG, Config
from . import store
from .sources import FootballDataCoUk, FootballDataOrg, window_dates
from .validation import merge_sources, validate

log = logging.getLogger(__name__)

CUP_COMPETITIONS = ("CL",)  # football-data.org free tier; FA Cup / League Cup need a paid plan


def update(cfg: Config = CONFIG) -> dict:
    warnings: list[str] = []
    frames: list[pd.DataFrame] = []

    csv = FootballDataCoUk(cfg.league_code, cfg.league_timezone)
    for season in cfg.history_seasons:
        try:
            df, w = csv.results(season)
            frames.append(df)
            warnings += w
        except Exception as e:  # provider outage must not kill the pipeline
            warnings.append(f"history {season} failed: {e}")
            log.exception("history %s", season)

    fixture_source = "none"
    today = datetime.now(timezone.utc).date()
    start, end = window_dates(today, cfg.window_days)
    if cfg.api_key:
        api = FootballDataOrg(cfg.api_key)
        try:
            df, w = api.matches(cfg.league_api_code, start, end, cfg.league_api_code)
            frames.append(df)
            warnings += w
            fixture_source = api.name
        except Exception as e:
            warnings.append(f"football-data.org fixtures failed: {e}")
        if cfg.include_cups_in_fatigue:
            # cup games in the recent past count towards rest/fatigue, so start 14 days back
            for comp in CUP_COMPETITIONS:
                try:
                    df, w = api.matches(comp, start - pd.Timedelta(days=14), end, cfg.league_api_code)
                    frames.append(df)
                    warnings += w
                except Exception as e:
                    warnings.append(f"cup {comp} failed: {e}")
    if fixture_source == "none":
        try:
            df, w = csv.fixtures()
            frames.append(df)
            warnings += w
            fixture_source = csv.name
            warnings.append("No FOOTBALL_DATA_API_KEY: fixtures come from football-data.co.uk, which only lists "
                            "about the next week — the 30-day window is incomplete and cup games are missing")
        except Exception as e:
            warnings.append(f"fixtures fallback failed: {e}")

    if not frames:
        raise RuntimeError("no data fetched from any source: " + "; ".join(warnings))
    matches = merge_sources(frames)
    warnings += validate(matches)
    store.save_matches(matches)
    now = datetime.now(timezone.utc).isoformat()
    meta = store.update_metadata(
        last_fixture_fetch=now, last_results_update=now, fixture_source=fixture_source,
        data_warnings=warnings, n_matches=len(matches),
    )
    for w in warnings:
        log.warning(w)
    return meta
