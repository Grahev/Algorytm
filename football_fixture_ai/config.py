"""Central configuration. Values marked 'start' are PRD starting points to be tuned in validation."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
ARTIFACTS_DIR = ROOT / "artifacts"


@dataclass(frozen=True)
class EloConfig:
    initial_rating: float = 1500.0
    k: float = 20.0
    home_advantage: float = 60.0          # Elo points added to home side in expectation
    goal_diff_multiplier: bool = True     # margin-of-victory correction
    season_regression: float = 0.25       # pull towards league mean between seasons
    promoted_rating_offset: float = -75.0  # newly promoted teams start below the mean


@dataclass(frozen=True)
class Config:
    league_code: str = "E0"               # football-data.co.uk code (Premier League)
    league_name: str = "Premier League"
    league_api_code: str = "PL"           # football-data.org competition code
    league_timezone: str = "Europe/London"
    history_seasons: tuple[str, ...] = ("2021", "2122", "2223", "2324", "2425", "2526", "2627")
    window_days: int = 30
    form_half_life_days: float = 21.0     # start
    hybrid_alpha_elo: float = 0.35        # start; tuned on validation, see models/hybrid_model.py
    fdr_avg_weight: float = 0.65          # start
    fdr_peak_weight: float = 0.35         # start
    peak_window_days: int = 7
    n_simulations: int = 20_000
    include_cups_in_fatigue: bool = True  # cup games affect rest features, not league EP/FDR
    random_seed: int | None = None        # set for reproducible runs; tests always seed
    elo: EloConfig = field(default_factory=EloConfig)

    @property
    def api_key(self) -> str | None:
        return os.environ.get("FOOTBALL_DATA_API_KEY")


CONFIG = Config()
