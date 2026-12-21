"""Machine-learned projections: boosted trees, one set per stat.

The trees learn how far tonight should sit from a player's season
average. A second step turns that into calibrated chances, fitted on a
season the trees did not see.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from propfinder.features import STATS
from propfinder.model import MIN_EXPECTED, StatModel, fit_chances

ROUNDS = 450
TREE_MIN_MINUTES = 10.0
SETTINGS = {
    "objective": "poisson",
    "learning_rate": 0.02,
    "num_leaves": 15,
    "min_data_in_leaf": 300,
    "feature_fraction": 0.25,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l2": 20,
    "verbose": -1,
    "seed": 1,
}
NOT_INPUTS = {"pid", "name", "date", "game_id", "min", *STATS} | {
    f"{stat}_values" for stat in STATS
}


def inputs(rows: pd.DataFrame) -> list[str]:
    """List the columns the trees may learn from."""
    return [column for column in rows.columns if column not in NOT_INPUTS]


def _start(rows: pd.DataFrame, stat: str) -> np.ndarray:
    """Season average, where every prediction starts."""
    return np.maximum(rows[f"{stat}_mean"].to_numpy(float), MIN_EXPECTED)


def train(rows: pd.DataFrame) -> dict[str, lgb.Booster]:
    """Learn every stat from past player-games."""
    rows = rows[rows.min_mean >= TREE_MIN_MINUTES]
    names = inputs(rows)
    return {
        stat: lgb.train(
            SETTINGS,
            lgb.Dataset(
                rows[names],
                rows[stat],
                init_score=np.log(_start(rows, stat)),
            ),
            ROUNDS,
        )
        for stat in STATS
    }


def project(
    trees: dict[str, lgb.Booster], rows: pd.DataFrame, stat: str
) -> np.ndarray:
    """Return expected output for each row."""
    booster = trees[stat]
    lift = booster.predict(rows[booster.feature_name()], raw_score=True)
    return np.exp(lift) * _start(rows, stat)


def calibrate(
    trees: dict[str, lgb.Booster],
    rows: pd.DataFrame,
    models: dict[str, StatModel],
) -> dict[str, StatModel]:
    """Refit the chance step on a season the trees have not seen."""
    out = dict(models)
    for stat in STATS:
        mean = project(trees, rows, stat)
        chances = fit_chances(rows, stat, mean)
        out[stat] = replace(models[stat], **chances)
    return out


def save(trees: dict[str, lgb.Booster], folder: Path) -> None:
    """Write one model file per stat."""
    folder.mkdir(exist_ok=True)
    for stat, booster in trees.items():
        booster.save_model(str(folder / f"{stat}.txt"))


def load(folder: Path) -> dict[str, lgb.Booster]:
    """Read the model files."""
    return {
        stat: lgb.Booster(model_file=str(folder / f"{stat}.txt"))
        for stat in STATS
    }
