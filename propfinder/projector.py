"""Project minutes and a full box score for every player.

A minutes model goes first. Fourteen box-score counts follow, each the
average of boosted trees and a small neural network. Both start from a
plain guess, recent minutes times long-run rate, and learn how far to
move it. Training lives in train.py.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from propfinder.memory import feature_names
from propfinder.records import NAMES
from propfinder.stats import SUMS, add_up

TARGETS = (*NAMES, "MIN")
RATE_WEIGHTS = {"12": 0.3, "30": 0.4, "90": 0.3}
MINUTE_WEIGHTS = {"2": 0.2, "5": 0.35, "12": 0.45}
PADDING_GAMES = 4.0
MOST_LIFT = 1.2
MINUTES_RANGE = (2.0, 45.0)
SMALLEST, SMALLEST_SUM = 1e-3, 0.02
NOT_LEARNED = "season"


def complete(table: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    """Add the betting line and a few ratios to a player's history.

    Args:
        table: One row per player, as named by `memory.feature_names`.
        context: Matching rows with spread (from the player's side),
            total, month, playoff and season.
    """
    t = table.copy()
    t["spread"], t["total"] = context["spread"], context["total"]
    t["imp"] = t.total / 2 - t.spread / 2
    t["imp_r"] = t.imp / t.tpts_20
    t["tot_r"] = t.total / (t.tpts_20 + t.opts_20)
    t["abs_sp"] = t.spread.abs()
    t["month"], t["playoff"] = context["month"], context["playoff"]
    t["opp_min"] = 240 / t.av_min
    t["opp_use"] = t.tfor_FGA_20 * t.tpace_20 / 100 / t.av_use
    t["dvac"] = t.vac_min - t.rv_min
    t["dvac_use"] = t.vac_use - t.rv_use
    t["min_b"] = sum(w * t[f"min_{k}"] for k, w in MINUTE_WEIGHTS.items())
    for life in ("12", "30"):
        shots = t[f"FGA_{life}"] + 0.44 * t[f"FTA_{life}"]
        t[f"use_{life}"] = shots + t[f"TOV_{life}"]
        t[f"sh_{life}"] = t[f"use_{life}"] / (t.tpace_20 * 0.15)
        t[f"ts_{life}"] = t[f"PTS_{life}"] / (2 * shots).clip(lower=1)
        tries = t[f"FGA_{life}"].clip(lower=1)
        t[f"f3_{life}"] = t[f"FG3A_{life}"] / tries
    t["min_share"] = t.min_12 * t.opp_min
    t["use_share"] = t.use_12 * t.min_12 / 36 * t.opp_use
    return t.astype(np.float32)


def input_names() -> list[str]:
    """Name every column `complete` returns, in order."""
    names = feature_names()
    blank = pd.DataFrame(np.ones((1, len(names))), columns=names)
    facts = ("spread", "total", "month", "playoff")
    return list(complete(blank, blank.assign(**dict.fromkeys(facts, 1.0))))


def guess_minutes(table: pd.DataFrame) -> np.ndarray:
    """Recent minutes, where the minutes model starts."""
    return table.min_b.clip(3, 42).fillna(12).to_numpy(float)


def guess(
    table: pd.DataFrame, minutes: np.ndarray, stat: str, league: float
) -> np.ndarray:
    """Expected minutes times a player's rate, padded for newcomers.

    Args:
        table: Completed inputs.
        minutes: Expected minutes.
        stat: One of the fourteen counts.
        league: The league's average per 36 minutes.
    """
    rate = sum(w * table[f"{stat}_{k}"] for k, w in RATE_WEIGHTS.items())
    seen = table.w30.clip(0, 30)
    trust = seen / (seen + PADDING_GAMES)
    padded = (trust * rate + (1 - trust) * league).clip(lower=0.05 * league)
    level = padded.fillna(league).to_numpy(float)
    return np.maximum(level * np.clip(minutes, *MINUTES_RANGE) / 36, SMALLEST)


@dataclass
class Network:
    """A few small neural networks that vote, stored as plain arrays."""

    center: np.ndarray
    low: np.ndarray
    high: np.ndarray
    scale: np.ndarray
    members: list[list[tuple[np.ndarray, np.ndarray]]]

    def inputs(self, table: pd.DataFrame) -> np.ndarray:
        """Scale every column and mark games without a betting line."""
        x = table.to_numpy(np.float32)
        scaled = (np.clip(x, self.low, self.high) - self.center) / self.scale
        blank = np.isnan(table["spread"].to_numpy(np.float32))
        tidy = np.nan_to_num(np.clip(scaled, -5, 5))
        return np.column_stack([tidy, blank.astype(np.float32)])

    def lifts(self, table: pd.DataFrame) -> np.ndarray:
        """How far to move each starting guess, on a log scale."""
        x, votes = self.inputs(table), []
        for layers in self.members:
            signal = x
            for weight, bias in layers[:-1]:
                signal = signal @ weight + bias
                signal = signal / (1 + np.exp(-np.clip(signal, -50, 50)))
            weight, bias = layers[-1]
            votes.append(
                np.clip(signal @ weight + bias, -MOST_LIFT, MOST_LIFT)
            )
        return np.mean(votes, axis=0)


@dataclass
class Projector:
    """The trained models, ready to use."""

    minutes: lgb.Booster
    trees: dict[str, lgb.Booster]
    network: Network
    league: dict[str, float]

    def expect_minutes(self, table: pd.DataFrame) -> np.ndarray:
        """Expected minutes for each row."""
        start = guess_minutes(table)
        rows = table.assign(b=start)[self.minutes.feature_name()]
        return start + self.minutes.predict(rows, raw_score=True)

    def project(self, table: pd.DataFrame) -> pd.DataFrame:
        """Expected minutes, counts and combined stats for each row."""
        minutes = self.expect_minutes(table)
        rows = table.assign(pmin=minutes.astype(np.float32))
        lifts, out = self.network.lifts(rows), {"MIN": minutes}
        for spot, stat in enumerate(NAMES):
            start = guess(rows, minutes, stat, self.league[stat])
            booster = self.trees[stat]
            tree = booster.predict(
                rows.assign(b=start)[booster.feature_name()], raw_score=True
            )
            votes = np.exp(tree) + np.exp(lifts[:, spot])
            out[stat] = start * votes / 2
        return combine(pd.DataFrame(out, index=table.index))


def combine(counts: pd.DataFrame) -> pd.DataFrame:
    """Add rebounds, twos and the combined stats books offer."""
    out = counts.copy()
    for name, parts in SUMS.items():
        out[name] = add_up(out, parts).clip(lower=SMALLEST_SUM)
    return out


def _tree_path(folder: Path, name: str) -> Path:
    return folder / f"{name}.txt.gz"


def save(projector: Projector, folder: Path) -> None:
    """Write every trained part to a folder."""
    folder.mkdir(exist_ok=True)
    boosters = {"minutes": projector.minutes, **projector.trees}
    for name, booster in boosters.items():
        text = booster.model_to_string().encode("utf-8")
        path = _tree_path(folder, name)
        path.write_bytes(gzip.compress(text, mtime=0))
    net = projector.network
    data = {k: getattr(net, k) for k in ("center", "low", "high", "scale")}
    for m, layers in enumerate(net.members):
        for n, (weight, bias) in enumerate(layers):
            data[f"w_{m}_{n}"] = weight.astype(np.float32)
            data[f"b_{m}_{n}"] = bias.astype(np.float32)
    data["league"] = np.array([projector.league[s] for s in NAMES])
    np.savez_compressed(folder / "network.npz", **data)


def load(folder: Path) -> Projector:
    """Read the trained parts back."""
    boosters = {
        name: lgb.Booster(
            model_str=gzip.decompress(
                _tree_path(folder, name).read_bytes()
            ).decode("utf-8")
        )
        for name in ("minutes", *NAMES)
    }
    with np.load(folder / "network.npz") as data:
        members: dict[int, list] = {}
        for key in sorted(k for k in data.files if k.startswith("w_")):
            _, m, n = key.split("_")
            layer = (data[key], data[f"b_{m}_{n}"])
            members.setdefault(int(m), []).append(layer)
        network = Network(
            *(data[k] for k in ("center", "low", "high", "scale")),
            [members[m] for m in sorted(members)],
        )
        league = dict(zip(NAMES, map(float, data["league"])))
    return Projector(boosters.pop("minutes"), boosters, network, league)
