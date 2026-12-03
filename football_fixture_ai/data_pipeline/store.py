"""Storage layer. MVP uses CSV/JSON files under data/; swap for PostgreSQL by reimplementing
these functions with the same signatures."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..config import ARTIFACTS_DIR, PROCESSED_DIR
from .sources import MATCH_COLUMNS

MATCHES_PATH = PROCESSED_DIR / "matches.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"


def save_matches(df: pd.DataFrame, path: Path = MATCHES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[MATCH_COLUMNS].to_csv(path, index=False)


def load_matches(path: Path = MATCHES_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run `python main.py update` first")
    df = pd.read_csv(path)
    df["kickoff_at"] = pd.to_datetime(df["kickoff_at"], utc=True)
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True, format="mixed")
    df["season"] = df["season"].astype(str).str.zfill(4)
    return df


def read_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text()) if METADATA_PATH.exists() else {}


def update_metadata(**fields) -> dict:
    meta = read_metadata()
    meta.update(fields)
    meta["metadata_updated_at"] = datetime.now(timezone.utc).isoformat()
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(meta, indent=2, default=str))
    return meta
