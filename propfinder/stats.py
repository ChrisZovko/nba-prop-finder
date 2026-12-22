"""Stats made by adding up others."""

from __future__ import annotations

import pandas as pd

COMBOS: dict[str, tuple[str, ...]] = {
    "PRA": ("PTS", "REB", "AST"),
    "PR": ("PTS", "REB"),
    "PA": ("PTS", "AST"),
    "RA": ("REB", "AST"),
    "STOCKS": ("STL", "BLK"),
}
SUMS: dict[str, tuple[str, ...]] = {
    "REB": ("OREB", "DREB"),
    "FG2A": ("FGA", "-FG3A"),
    "FG2M": ("FGM", "-FG3M"),
} | COMBOS


def add_up(
    values: pd.DataFrame | dict[str, float], parts: tuple[str, ...]
) -> pd.Series | float:
    """Add a combined stat's parts. A leading minus sign takes one away."""
    return sum(
        -values[part[1:]] if part[0] == "-" else values[part] for part in parts
    )
