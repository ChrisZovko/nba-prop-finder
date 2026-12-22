"""The simple model behind "what if he sits?", and the shared curve.

The trained models give the main projection. This small linear one says
how much to move it when a person switches a teammate in or out.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

from propfinder.features import FULL_LOAD_MINUTES, STATS

TRAIN_MIN_GAMES = 15
TRAIN_MIN_MINUTES = 12.0
MINUTES_KEY = "MIN"
MIN_EXPECTED = 0.05
FEATURES = ("mean", "form", "minutes", "gap", "opp", "home", "b2b", "one")


@dataclass(frozen=True)
class StatModel:
    """Fitted numbers for one stat."""

    weights: list[float]
    spread: float
    book_spread: float = 0.0

    @property
    def ladder(self) -> float:
        """Spread that matches the book's own ladder, once measured."""
        return self.book_spread or self.spread


def room(recent: np.ndarray) -> np.ndarray:
    """Share of a full workload a player still has free."""
    free = np.clip(FULL_LOAD_MINUTES - recent, 0, None)
    return free / FULL_LOAD_MINUTES


def minutes_design(rows: pd.DataFrame) -> np.ndarray:
    """Inputs for tonight's minutes: habits plus who is missing."""
    free = room(rows["min_recent"])
    return np.column_stack(
        [
            rows["min_mean"],
            rows["min_recent"] - rows["min_mean"],
            rows["min_last"] - rows["min_recent"],
            rows["gap_same"],
            rows["gap_min"],
            free * rows["gap_same"],
            free * rows["gap_min"],
            free,
            rows["b2b"],
            np.ones(len(rows)),
        ]
    ).astype(float)


def with_minutes(rows: pd.DataFrame, model: StatModel) -> pd.DataFrame:
    """Add projected minutes to each row."""
    projected = minutes_design(rows) @ np.array(model.weights)
    return rows.assign(min_proj=np.clip(projected, 1, 44))


def design(rows: pd.DataFrame, stat: str) -> np.ndarray:
    """Build the linear model's inputs, in the order of FEATURES."""
    mean = rows[f"{stat}_mean"]
    return np.column_stack(
        [
            mean,
            rows[f"{stat}_recent"] - mean,
            mean * (rows["min_proj"] / rows["min_mean"] - 1),
            rows[f"{stat}_gap"],
            mean * (rows[f"{stat}_opp"] - 1),
            mean * rows["home"],
            mean * rows["b2b"],
            np.ones(len(rows)),
        ]
    ).astype(float)


def expected(model: StatModel, rows: pd.DataFrame, stat: str) -> np.ndarray:
    """Return each row's expected output for a stat."""
    raw = design(rows, stat) @ np.array(model.weights)
    return np.clip(raw, MIN_EXPECTED, None)


def tail(mean: np.ndarray, spread: float, target: int) -> np.ndarray:
    """Chance of reaching at least `target` given an expected value."""
    if spread <= 1.02:
        return poisson.sf(target - 1, mean)
    return nbinom.sf(target - 1, mean / (spread - 1), 1 / spread)


def usable(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep player-games with enough history to learn from."""
    keep = (rows.n >= TRAIN_MIN_GAMES) & (rows.min_mean >= TRAIN_MIN_MINUTES)
    return rows[keep].reset_index(drop=True)


def _ridge(inputs: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Least squares, held back slightly so no weight runs away."""
    square = inputs.T @ inputs + np.eye(inputs.shape[1])
    return np.linalg.solve(square, inputs.T @ actual)


def fit(rows: pd.DataFrame) -> dict[str, StatModel]:
    """Fit every stat on past player-games."""
    rows = usable(rows)
    inputs, actual = minutes_design(rows), rows["min"].to_numpy(float)
    weights = _ridge(inputs, actual)
    minutes = StatModel([round(float(w), 5) for w in weights], 0)
    rows = with_minutes(rows, minutes)
    return {MINUTES_KEY: minutes} | {s: _fit_stat(rows, s) for s in STATS}


def _fit_stat(rows: pd.DataFrame, stat: str) -> StatModel:
    """Fit one stat's projection and spread."""
    inputs, actual = design(rows, stat), rows[stat].to_numpy(float)
    weights = _ridge(inputs, actual)
    mean = np.clip(inputs @ weights, MIN_EXPECTED, None)
    spread = max(1.0, float(np.mean((actual - mean) ** 2 / mean)))
    return StatModel([round(float(w), 5) for w in weights], round(spread, 4))


def save(models: dict[str, StatModel], path: str) -> None:
    """Write fitted numbers to JSON."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({k: asdict(v) for k, v in models.items()}, handle, indent=1)


def load(path: str) -> dict[str, StatModel]:
    """Read fitted numbers from JSON."""
    with open(path, encoding="utf-8") as handle:
        return {k: StatModel(**v) for k, v in json.load(handle).items()}
