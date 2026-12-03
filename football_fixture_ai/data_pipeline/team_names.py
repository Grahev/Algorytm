"""Canonical team names across providers. Unknown names are reported, never silently guessed."""
from __future__ import annotations

import re

# Canonical name = football-data.co.uk spelling (our history source).
ALIASES: dict[str, str] = {
    "arsenal": "Arsenal",
    "aston villa": "Aston Villa",
    "bournemouth": "Bournemouth",
    "brentford": "Brentford",
    "brighton & hove albion": "Brighton",
    "brighton hove albion": "Brighton",
    "brighton": "Brighton",
    "burnley": "Burnley",
    "chelsea": "Chelsea",
    "coventry city": "Coventry",
    "coventry": "Coventry",
    "crystal palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "ipswich town": "Ipswich",
    "ipswich": "Ipswich",
    "leeds united": "Leeds",
    "leeds": "Leeds",
    "leicester city": "Leicester",
    "leicester": "Leicester",
    "liverpool": "Liverpool",
    "luton town": "Luton",
    "luton": "Luton",
    "manchester city": "Man City",
    "man city": "Man City",
    "manchester united": "Man United",
    "man united": "Man United",
    "newcastle united": "Newcastle",
    "newcastle": "Newcastle",
    "norwich city": "Norwich",
    "norwich": "Norwich",
    "nottingham forest": "Nott'm Forest",
    "nott'm forest": "Nott'm Forest",
    "sheffield united": "Sheffield United",
    "sheffield utd": "Sheffield United",
    "southampton": "Southampton",
    "sunderland": "Sunderland",
    "tottenham hotspur": "Tottenham",
    "tottenham": "Tottenham",
    "watford": "Watford",
    "west bromwich albion": "West Brom",
    "west brom": "West Brom",
    "west ham united": "West Ham",
    "west ham": "West Ham",
    "wolverhampton wanderers": "Wolves",
    "wolves": "Wolves",
    "middlesbrough": "Middlesbrough",
    "hull city": "Hull",
    "hull": "Hull",
}


def _key(name: str) -> str:
    n = re.sub(r"\b(fc|afc)\b", "", name.lower())
    return re.sub(r"\s+", " ", n).strip()


def canonical(name: str) -> str | None:
    """Return the canonical name, or None if the team is unknown (caller must report it)."""
    return ALIASES.get(_key(name))
