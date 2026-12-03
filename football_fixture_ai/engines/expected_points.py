"""Expected Points (PRD §12, §14)."""
from __future__ import annotations

import numpy as np


def expected_points(p_win, p_draw):
    """EP = 3·P(win) + P(draw), in [0, 3]."""
    return 3.0 * np.asarray(p_win, dtype=float) + np.asarray(p_draw, dtype=float)


def match_expected_points(p_home: float, p_draw: float, p_away: float) -> tuple[float, float]:
    """(EP home, EP away) — each side uses its own win probability."""
    return float(expected_points(p_home, p_draw)), float(expected_points(p_away, p_draw))
