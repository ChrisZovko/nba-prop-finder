"""Let the sportsbooks' numbers improve every projection.

Books price five stats well, and their numbers carry news a box score
cannot. When a book's points line sits above our projection, shots,
free throws and minutes tend to run high too. The weights here say how
much, for every stat, and were learned from two seasons of prices.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import nbinom

SOURCES = ("PTS", "REB", "AST", "FG3M", "PRA")
GAP_LIMIT, MOVE_LIMIT = 0.8, 1.0
MINUTES_LIMITS = (8.0, 42.0)
USUAL_MINUTES = 28.0
SPREAD_LIMITS = (-9.0, 3.0)


@dataclass(frozen=True)
class Evidence:
    """How to read the books, and how widely results scatter."""

    typical: dict[str, float]
    pull: dict[str, list[float]]
    scatter: dict[str, list[float]]

    def gaps(
        self, projected: dict[str, float], books: dict[str, float]
    ) -> np.ndarray:
        """How far each book number sits from ours, beyond the usual."""
        out = np.zeros(len(SOURCES))
        for spot, stat in enumerate(SOURCES):
            if stat in books and projected.get(stat, 0) > 0:
                gap = float(np.log(books[stat] / projected[stat]))
                limited = np.clip(gap, -GAP_LIMIT, GAP_LIMIT)
                out[spot] = limited - self.typical[stat]
        return out

    def update(
        self, projected: dict[str, float], books: dict[str, float]
    ) -> dict[str, float]:
        """Move every projection by what the books imply."""
        if not any(stat in books for stat in SOURCES):
            return dict(projected)
        gaps, out = self.gaps(projected, books), dict(projected)
        for stat, weights in self.pull.items():
            if stat in projected:
                move = weights[0] + float(np.dot(weights[1:], gaps))
                move = float(np.clip(move, -MOVE_LIMIT, MOVE_LIMIT))
                out[stat] = projected[stat] * float(np.exp(move))
        return out

    def spread(self, stat: str, mean: float, minutes: float) -> float:
        """Variance divided by mean, wider for unsteady stats."""
        base, size, clock = self.scatter[stat]
        floor = np.clip(minutes, *MINUTES_LIMITS) / USUAL_MINUTES
        score = base + size * np.log(mean) + clock * np.log(floor)
        return 1 + float(np.exp(np.clip(score, *SPREAD_LIMITS)))

    def chance_over(
        self, stat: str, mean: float, minutes: float, line: float
    ) -> float:
        """Chance of beating a line, leaving exact ties out."""
        spread = max(self.spread(stat, mean, minutes), 1.0005)
        shape = (mean / (spread - 1), 1 / spread)
        above = float(nbinom.sf(np.floor(line), *shape))
        below = float(nbinom.cdf(np.ceil(line) - 1, *shape))
        return above / (above + below)


def load(path: Path) -> Evidence:
    """Read the learned weights."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Evidence(raw["typical"], raw["pull"], raw["scatter"])
