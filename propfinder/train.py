"""Retrain every projection: python -m propfinder.train

Reads all box scores since 2011-12 and learns from seasons that have
finished, giving recent ones more say. Needs requirements-train.txt.
Takes about half an hour on two processors.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import lightgbm as lgb
import numpy as np
import optax
import pandas as pd

from propfinder import games, history, memory, model, projector, tonight
from propfinder.features import build_rows, load_games
from propfinder.memory import Memory
from propfinder.projector import MOST_LIFT, TARGETS, Network, Projector
from propfinder.records import COUNTS, NAMES, SPOT
from propfinder.refresh import ROOT, SOURCE, download, season_for

FIRST_SEASON, FIRST_LEARNED = 2012, 2013
SEASON_FADE = 0.88
SCORE_SHRINK = 100.0
FEWEST_MINUTES, FEWEST_GAMES = 8.0, 1.0
PLAYOFFS = 3
MINUTE_ROUNDS, COUNT_ROUNDS = 450, 400
TREES = {
    "learning_rate": 0.03,
    "num_leaves": 64,
    "min_data_in_leaf": 400,
    "feature_fraction": 0.35,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l2": 20,
    "max_bin": 127,
    "verbosity": -1,
    "seed": 1,
}
RELATED = {
    "PTS": "PTS FGM FGA FG3M FG3A FTM FTA TOV AST",
    "FGM": "FGA FGM FG3A FG3M PTS FTA",
    "FGA": "FGA FGM FG3A PTS FTA AST TOV",
    "FG3M": "FG3M FG3A FGA PTS FTM FTA",
    "FG3A": "FG3M FG3A FGA PTS",
    "FTM": "FTA FTM FGA FG3A PTS",
    "FTA": "FTA FTM FGA FG3A PTS PF",
    "OREB": "OREB DREB BLK FG3A",
    "DREB": "OREB DREB BLK FG3A",
    "AST": "AST TOV FGA PTS STL",
    "STL": "STL PF TOV BLK",
    "BLK": "BLK OREB DREB PF",
    "TOV": "TOV AST FGA FTA STL",
    "PF": "PF BLK STL OREB",
    "MIN": "PTS PF FGA",
}
NOISE = {
    "PTS": 2.9,
    "FGM": 1.3,
    "FGA": 1.7,
    "FG3M": 1.1,
    "FG3A": 1.35,
    "FTM": 1.7,
    "FTA": 1.9,
    "OREB": 1.25,
    "DREB": 1.45,
    "AST": 1.35,
    "STL": 1.05,
    "BLK": 1.15,
    "TOV": 1.1,
    "PF": 0.85,
    "MIN": 1.4,
}
BATCH, SAMPLE, CHUNK = 2048, 60_000, 40_000
LOG = logging.getLogger("propfinder")


@dataclass(frozen=True)
class Shape:
    """One neural network's size and how hard it is held back."""

    hidden: tuple[int, int]
    drop: float
    passes: int
    decay: float


SHAPES = (
    Shape((256, 128), 0.40, 9, 0.001),
    Shape((128, 64), 0.20, 9, 0.001),
    Shape((192, 96), 0.35, 8, 0.030),
)
SEEDS = (0, 1)


@dataclass
class Lessons:
    """Everything to learn from, one row per player-game."""

    table: pd.DataFrame
    actual: pd.DataFrame
    season: np.ndarray

    def weights(self) -> np.ndarray:
        """Recent seasons count for more."""
        return SEASON_FADE ** (self.season.max() - self.season)


def get_seasons(last: int) -> list[pd.DataFrame]:
    """Download every season up to and including `last`."""
    folder = f"{SOURCE}/player_box/parquet"
    return [
        history.read_season(
            download(
                f"{folder}/player_box_{year}.parquet",
                ROOT / "data" / f"box_{year}.parquet",
            )
        )
        for year in range(FIRST_SEASON, last + 1)
    ]


def closing_lines() -> pd.DataFrame:
    """Closing spreads and totals since 2020, by game."""
    path = download(
        f"{SOURCE}/betting_lines/closing_lines_odds_api.parquet",
        ROOT / "data" / "closing_lines.parquet",
    )
    lines = pd.read_parquet(
        path, columns=["game_id", "home_point", "over_under"]
    )
    return lines.assign(game_id=lines.game_id.astype(int)).set_index("game_id")


def replay(
    seasons: list[pd.DataFrame], seed: int = 5
) -> tuple[np.ndarray, Memory]:
    """Describe every player before every game, then learn from it.

    Half the games see the true lineup and half only the last one, so the
    models cope with both early and late news.
    """
    store, coin, blocks = Memory(), np.random.default_rng(seed), []
    for season in seasons:
        for _, game in history.each_game(season):
            opening = any(
                store.teams.season[store.team_spot(t)] != game.season
                for t in game.teams
            )
            told = opening or coin.random() < 0.5
            playing = tonight.lineups(store, game) if told else (None, None)
            blocks.append(store.describe(game, playing).astype(np.float32))
            store.observe(game)
    return np.vstack(blocks), store


def gather(
    seasons: list[pd.DataFrame], lines: pd.DataFrame
) -> tuple[Lessons, Memory]:
    """Build the inputs and answers for every season."""
    described, store = replay(seasons)
    rows = pd.concat(seasons, ignore_index=True)
    sign = np.where(rows.home_away == "home", 1, -1)
    context = pd.DataFrame(
        {
            "spread": rows.game_id.map(lines.home_point) * sign,
            "total": rows.game_id.map(lines.over_under),
            "month": pd.to_datetime(rows.game_date).dt.month,
            "playoff": (rows.season_type == PLAYOFFS).astype(float),
        }
    )
    table = pd.DataFrame(described, columns=memory.feature_names())
    actual = rows[["minutes", *COUNTS.values()]].astype(float)
    actual.columns = ["MIN", *NAMES]
    played = rows.minutes > 0
    lessons = Lessons(
        projector.complete(table, context)[played].reset_index(drop=True),
        actual[played].reset_index(drop=True),
        rows.season[played].to_numpy(int),
    )
    return lessons, store


def useful(table: pd.DataFrame, target: str) -> list[str]:
    """Leave out box-score columns that have little to do with a stat."""
    related = set(RELATED[target].split())
    out = []
    for column in table.columns:
        about = {part for part in column.split("_") if part in COUNTS}
        if not about or about & related:
            out.append(column)
    return out


def grow(
    table: pd.DataFrame,
    actual: np.ndarray,
    start: np.ndarray,
    weights: np.ndarray,
    target: str,
) -> lgb.Booster:
    """Boost trees from a starting guess."""
    rows = table[useful(table, target)].assign(b=start)
    is_minutes = target == "MIN"
    data = lgb.Dataset(
        rows,
        actual,
        weight=weights,
        init_score=start if is_minutes else np.log(start),
    )
    settings = TREES | {"objective": "l2" if is_minutes else "poisson"}
    return lgb.train(
        settings, data, MINUTE_ROUNDS if is_minutes else COUNT_ROUNDS
    )


def past_minutes(lessons: Lessons) -> np.ndarray:
    """Expected minutes for each row, learned only from earlier seasons."""
    table, season = lessons.table, lessons.season
    start = projector.guess_minutes(table)
    out, known = np.full(len(table), np.nan), table.min_12 >= FEWEST_MINUTES
    for year in range(FIRST_LEARNED, season.max() + 1):
        past, now = (season < year) & known.to_numpy(), season == year
        fade = SEASON_FADE ** (year - 1 - season[past])
        actual = lessons.actual.MIN.to_numpy()[past]
        trees = grow(table[past], actual, start[past], fade, "MIN")
        rows = table[now].assign(b=start[now])[trees.feature_name()]
        out[now] = start[now] + trees.predict(rows, raw_score=True)
        LOG.info("Minutes for %d done", year)
    return out


def first_network(key: jax.Array, sizes: list[int]) -> list:
    """Small random weights, with the last layer close to zero."""
    keys, layers = jax.random.split(key, len(sizes)), []
    for n, (wide, narrow) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = n == len(sizes) - 2
        size = np.sqrt(2 / wide) * (0.05 if last else 1)
        weight = jax.random.normal(keys[n], (wide, narrow)) * size
        layers.append((weight, jnp.zeros(narrow)))
    return layers


def signal(layers: list, x: jax.Array, key: jax.Array, drop: float):
    """Run the network with random units switched off."""
    for weight, bias in layers[:-1]:
        x = jax.nn.silu(x @ weight + bias)
        key, now = jax.random.split(key)
        x = x * jax.random.bernoulli(now, 1 - drop, x.shape) / (1 - drop)
    weight, bias = layers[-1]
    return jnp.clip(x @ weight + bias, -MOST_LIFT, MOST_LIFT)


def teach(
    x: np.ndarray,
    y: np.ndarray,
    start: np.ndarray,
    weights: np.ndarray,
    shape: Shape,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Train one network on every stat at once."""
    noise = jnp.array([1 / NOISE[t] for t in TARGETS])
    base = np.log(start).astype(np.float32)
    key = jax.random.PRNGKey(seed)
    layers = first_network(key, [x.shape[1], *shape.hidden, len(TARGETS)])
    steps = shape.passes * (len(x) // BATCH)
    pace = optax.warmup_cosine_decay_schedule(1e-4, 1.5e-3, 300, steps, 1e-5)
    optimizer = optax.adamw(pace, weight_decay=shape.decay)
    state = optimizer.init(layers)

    def miss(layers, x, y, base, w, key):
        lift = base + signal(layers, x, key, shape.drop)
        return (w[:, None] * (jnp.exp(lift) - y * lift) * noise).mean()

    @jax.jit
    def step(layers, state, batch, key):
        change, state = optimizer.update(
            jax.grad(miss)(layers, *batch, key), state, layers
        )
        return optax.apply_updates(layers, change), state

    shuffle = np.random.default_rng(seed)
    for _ in range(shape.passes):
        order = shuffle.permutation(len(x))
        for i in range(0, len(x) - BATCH + 1, BATCH):
            pick = order[i : i + BATCH]
            key, now = jax.random.split(key)
            batch = (x[pick], y[pick], base[pick], weights[pick])
            layers, state = step(layers, state, batch, now)
    return [(np.asarray(w), np.asarray(b)) for w, b in layers]


def scaling(x: np.ndarray) -> dict[str, np.ndarray]:
    """Robust centers and ranges, so one odd game cannot dominate."""
    some = np.random.default_rng(0).choice(len(x), min(len(x), SAMPLE), False)
    low, down, middle, up, high = np.nanpercentile(
        x[some], [1, 16, 50, 84, 99], 0
    )
    return {
        "center": middle,
        "low": low,
        "high": high,
        "scale": np.maximum((up - down) / 2, 1e-3),
    }


def fit(lessons: Lessons, likely: np.ndarray) -> Projector:
    """Train the minutes model, the trees and the networks.

    Args:
        lessons: Every player-game to learn from.
        likely: Expected minutes for each row, from `past_minutes`.
    """
    known = (lessons.table.min_12 >= FEWEST_MINUTES).to_numpy()
    keep = known & (lessons.table.w30 >= FEWEST_GAMES).to_numpy()
    keep &= ~np.isnan(likely)
    fade = lessons.weights()
    begin = projector.guess_minutes(lessons.table)
    minutes = grow(
        lessons.table[known],
        lessons.actual.MIN.to_numpy()[known],
        begin[known],
        fade[known],
        "MIN",
    )
    clock = likely[keep]
    table = lessons.table[keep].assign(pmin=clock.astype(np.float32))
    actual, fade = lessons.actual[keep], fade[keep].astype(np.float32)
    totals = lessons.actual.sum()
    league = {s: float(totals[s] / totals.MIN * 36) for s in NAMES}
    starts = {s: projector.guess(table, clock, s, league[s]) for s in NAMES}
    trees = {}
    for stat in NAMES:
        answer = actual[stat].to_numpy()
        trees[stat] = grow(table, answer, starts[stat], fade, stat)
        LOG.info("Trees for %s done", stat)
    network = Network(**scaling(table.to_numpy()), members=[])
    x = np.vstack(
        [
            network.inputs(table.iloc[i : i + CHUNK])
            for i in range(0, len(table), CHUNK)
        ]
    )
    y = actual[list(TARGETS)].to_numpy(np.float32)
    start = np.column_stack(
        [*starts.values(), np.clip(clock, *projector.MINUTES_RANGE)]
    )
    for shape in SHAPES:
        for seed in SEEDS:
            network.members.append(teach(x, y, start, fade, shape, seed))
            LOG.info("Network %d done", len(network.members))
    return Projector(minutes, trees, network, league)


def learn_scores(seasons: list[pd.DataFrame]) -> games.Caller:
    """Replay every season again and fit the rules for final scores."""
    store, ratings = Memory(), games.Ratings()
    rows, scores, years = [], [], []
    for season in seasons:
        for _, game in history.each_game(season):
            lineups = tonight.lineups(store, game)
            inputs = games.describe(store, ratings, game, lineups)
            points = [
                game.counts[game.side == s, SPOT["PTS"]].sum()
                for s in (game.home, 1 - game.home)
            ]
            if inputs is not None and min(points) > 0:
                rows.append(inputs)
                scores.append(points)
                years.append(game.season)
            ratings.observe(store, game)
            store.observe(game)
    home, away = np.array(scores).T
    fade = SEASON_FADE ** (max(years) - np.array(years))
    margin, total = (np.vstack(part) for part in zip(*rows))
    return games.Caller(
        games.fit(margin, home - away, fade, SCORE_SHRINK),
        games.fit(total, home + away, fade, SCORE_SHRINK),
        ratings,
    )


def what_if(last: int) -> dict[str, model.StatModel]:
    """Refit the simple model used when a person switches a player."""
    paths = [ROOT / "data" / f"box_{y}.parquet" for y in (last - 1, last)]
    rows = [build_rows(load_games(str(path))) for path in paths]
    return model.fit(pd.concat(rows, ignore_index=True))


def main() -> None:
    """Train on every finished season and save the results."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    finished = season_for(datetime.now()) - 1
    parser.add_argument("--last", type=int, default=finished)
    parser.add_argument("--out", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seasons = get_seasons(args.last)
    games.save(learn_scores(seasons), args.out / "games.npz")
    lessons, store = gather(seasons, closing_lines())
    LOG.info("%d player-games to learn from", len(lessons.table))
    projector.save(fit(lessons, past_minutes(lessons)), args.out)
    memory.save_memory(store, args.out / "memory.npz")
    model.save(what_if(args.last), str(args.out / "params.json"))


if __name__ == "__main__":
    main()
