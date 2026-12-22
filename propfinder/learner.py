"""A small rule that keeps learning: chances that improve every day.

This is logistic regression with a memory. It starts from weights
learned on past prices, remembers how sure it was of each one, and
nudges them after every finished day. Nothing has to be retrained.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STEPS = 6
FADE = 0.5 ** (1 / 60)
EXTREME = 0.003


def log_odds(chance: np.ndarray | float) -> np.ndarray:
    """Turn a chance into log-odds, kept away from 0 and 1."""
    safe = np.clip(chance, EXTREME, 1 - EXTREME)
    return np.log(safe / (1 - safe))


def to_chance(score: np.ndarray | float) -> np.ndarray:
    """Turn log-odds back into a chance."""
    return 1 / (1 + np.exp(-np.asarray(score, float)))


@dataclass
class Learner:
    """Weights, how sure we are of them, and the days already used."""

    names: list[str]
    weights: np.ndarray
    certainty: np.ndarray
    days: list[str] = field(default_factory=list)

    def chance(self, inputs: np.ndarray) -> np.ndarray:
        """Chance for each row of inputs."""
        return to_chance(inputs @ self.weights)

    def learn(
        self,
        inputs: np.ndarray,
        happened: np.ndarray,
        share: np.ndarray | None = None,
    ) -> None:
        """Update every weight with one day's results.

        Older days slowly count for less, by half after sixty days.

        Args:
            inputs: One row per line.
            happened: 1 where the event took place, otherwise 0.
            share: How much each row counts, for lines that overlap.
        """
        count = np.ones(len(inputs)) if share is None else share
        start, sure = self.weights, self.certainty * FADE
        now = start.copy()
        for _ in range(STEPS):
            chance = to_chance(inputs @ now)
            pull = inputs.T @ (count * (happened - chance))
            curve = count * chance * (1 - chance)
            bend = (inputs.T * curve) @ inputs + sure
            now = now + np.linalg.solve(bend, pull - sure @ (now - start))
        self.weights, self.certainty = now, bend

    def named(self) -> dict[str, float]:
        """Weights by name, for the site."""
        rounded = np.round(self.weights, 4).tolist()
        return dict(zip(self.names, rounded))

    def pack(self) -> dict:
        """Shape for a JSON file."""
        return {
            "names": self.names,
            "weights": np.round(self.weights, 5).tolist(),
            "certainty": np.round(self.certainty, 2).tolist(),
            "days": self.days,
        }


def unpack(raw: dict) -> Learner:
    """Read a rule back from its JSON shape."""
    return Learner(
        list(raw["names"]),
        np.array(raw["weights"], float),
        np.array(raw["certainty"], float),
        list(raw["days"]),
    )
