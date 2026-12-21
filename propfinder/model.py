"""Projection model: expected stat line, then the chance of each number.

Step 1 predicts a player's expected output with a small linear model.
Step 2 turns that into a chance of reaching any line with a negative
binomial curve, nudged by the player's own season hit rate.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from sklearn.linear_model import LogisticRegression, Ridge

from propfinder.features import FULL_LOAD_MINUTES, STATS

TRAIN_MIN_GAMES = 15
TRAIN_MIN_MINUTES = 12.0
MINUTES_KEY = "MIN"
HIT_PRIOR_GAMES = 15
MIN_EXPECTED = 0.05
FEATURES = ("mean", "form", "minutes", "gap", "opp", "home", "b2b", "one")
LADDERS: dict[str, range] = {
    "PTS": range(4, 46, 3),
    "REB": range(2, 16),
    "AST": range(1, 14),
    "FG3M": range(1, 7),
    "STL": range(1, 4),
    "BLK": range(1, 4),
    "TOV": range(1, 6),
    "PRA": range(10, 56, 5),
    "PR": range(8, 48, 4),
    "PA": range(8, 48, 4),
    "RA": range(3, 22, 2),
    "STOCKS": range(1, 5),
}


@dataclass(frozen=True)
class StatModel:
    """Fitted numbers for one stat."""

    weights: list[float]
    spread: float
    curve: float
    history: float
    offset: float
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


def _logit(odds_of: np.ndarray) -> np.ndarray:
    """Log-odds, kept away from 0 and 1."""
    safe = np.clip(odds_of, 0.003, 0.997)
    return np.log(safe / (1 - safe))


def blend_inputs(
    curve: np.ndarray, hits: np.ndarray, games: np.ndarray
) -> np.ndarray:
    """Pair the curve's chance with the steadied season hit rate."""
    steady = (hits + HIT_PRIOR_GAMES * curve) / (games + HIT_PRIOR_GAMES)
    return np.column_stack([_logit(curve), _logit(steady)])


def chance(
    model: StatModel,
    mean: np.ndarray,
    target: int,
    hits: np.ndarray,
    games: np.ndarray,
) -> np.ndarray:
    """Return the final chance of reaching at least `target`."""
    inputs = blend_inputs(tail(mean, model.spread, target), hits, games)
    score = inputs @ np.array([model.curve, model.history]) + model.offset
    return 1 / (1 + np.exp(-score))


def usable(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep player-games with enough history to learn from."""
    keep = (rows.n >= TRAIN_MIN_GAMES) & (rows.min_mean >= TRAIN_MIN_MINUTES)
    return rows[keep].reset_index(drop=True)


def fit(rows: pd.DataFrame) -> dict[str, StatModel]:
    """Fit every stat on past player-games."""
    rows = usable(rows)
    inputs, actual = minutes_design(rows), rows["min"].to_numpy(float)
    weights = Ridge(1.0, fit_intercept=False).fit(inputs, actual).coef_
    minutes = StatModel([round(float(w), 5) for w in weights], 0, 0, 0, 0)
    rows = with_minutes(rows, minutes)
    return {MINUTES_KEY: minutes} | {s: _fit_stat(rows, s) for s in STATS}


def _fit_stat(rows: pd.DataFrame, stat: str) -> StatModel:
    """Fit one stat's projection, spread and blend."""
    inputs, actual = design(rows, stat), rows[stat].to_numpy(float)
    weights = Ridge(1.0, fit_intercept=False).fit(inputs, actual).coef_
    mean = np.clip(inputs @ weights, MIN_EXPECTED, None)
    return StatModel(
        weights=[round(float(w), 5) for w in weights],
        **fit_chances(rows, stat, mean),
    )


def fit_chances(
    rows: pd.DataFrame, stat: str, mean: np.ndarray
) -> dict[str, float]:
    """Learn how to turn expected output into honest chances."""
    actual = rows[stat].to_numpy(float)
    spread = max(1.0, float(np.mean((actual - mean) ** 2 / mean)))
    xs, ys = [], []
    games = rows.n.to_numpy(float)
    for target in LADDERS[stat]:
        curve = tail(mean, spread, target)
        hits = count_hits(rows, stat, target)
        close = (curve > 0.03) & (curve < 0.97)
        xs.append(blend_inputs(curve, hits, games)[close])
        ys.append((actual >= target)[close])
    blend = LogisticRegression(C=100).fit(np.vstack(xs), np.concatenate(ys))
    return {
        "spread": round(spread, 4),
        "curve": round(float(blend.coef_[0][0]), 4),
        "history": round(float(blend.coef_[0][1]), 4),
        "offset": round(float(blend.intercept_[0]), 4),
    }


def count_hits(rows: pd.DataFrame, stat: str, target: int) -> np.ndarray:
    """Count each player's earlier games that reached the target."""
    return np.array(
        [
            sum(v >= target for v in values)
            for values in rows[f"{stat}_values"]
        ],
        dtype=float,
    )


def save(models: dict[str, StatModel], path: str) -> None:
    """Write fitted numbers to JSON."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({k: asdict(v) for k, v in models.items()}, handle, indent=1)


def load(path: str) -> dict[str, StatModel]:
    """Read fitted numbers from JSON."""
    with open(path, encoding="utf-8") as handle:
        return {k: StatModel(**v) for k, v in json.load(handle).items()}
