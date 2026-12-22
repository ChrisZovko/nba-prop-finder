"""Project everyone in a day's games, from who should be available."""

from __future__ import annotations

import urllib.error
from dataclasses import dataclass

import numpy as np
import pandas as pd

from propfinder import history, memory, odds
from propfinder.games import Ratings
from propfinder.memory import EPOCH, Memory
from propfinder.projector import Projector, complete
from propfinder.records import NAMES, Game

RETURNING_MINUTES = 15.0
PLAYOFF_MONTHS = (4, 5, 6)
PLAYOFF_START = 15
SOURCES = "odds/100"


@dataclass(frozen=True)
class Fixture:
    """An upcoming game."""

    game_id: int
    date: str
    season: int
    home: int
    away: int
    neutral: bool = False


@dataclass(frozen=True)
class Matchup:
    """A fixture, with the players expected to suit up for each team."""

    fixture: Fixture
    game: Game
    spots: tuple[np.ndarray, np.ndarray]


def replay(
    store: Memory, ratings: Ratings, season: pd.DataFrame, before: str
) -> None:
    """Bring what was saved up to date with this season's games."""
    days = pd.to_datetime(season.game_date).dt.strftime("%Y-%m-%d")
    for _, game in history.each_game(season[days < before]):
        ratings.observe(store, game)
        store.observe(game)


def fixtures(schedule: pd.DataFrame, date: str) -> list[Fixture]:
    """List one day's games with ESPN's team ids."""
    day = schedule[schedule.game_date.astype(str) == date]
    return [
        Fixture(
            int(r.game_id),
            date,
            int(r.season),
            int(r.home_id),
            int(r.away_id),
            bool(getattr(r, "neutral_site", False)),
        )
        for r in day.itertuples()
    ]


def fetch_line(game_id: int) -> tuple[float, float]:
    """Read the home spread and the total, or blanks if none is posted."""
    url = f"{odds.ESPN}/events/{game_id}/competitions/{game_id}/{SOURCES}"
    try:
        reply, _ = odds.get_json(url)
        spread, total = abs(float(reply["spread"])), float(reply["overUnder"])
        favorite = bool(reply["homeTeamOdds"]["favorite"])
    except (urllib.error.URLError, TimeoutError, KeyError, TypeError):
        return float("nan"), float("nan")
    return (-spread if favorite else spread), total


def lineups(store: Memory, game: Game) -> tuple[np.ndarray, np.ndarray]:
    """Everyone who was dressed and healthy, for each team."""
    who = store.spots(game.players)
    first, second = (who[game.ready & (game.side == s)] for s in (0, 1))
    return first, second


def _side(
    store: Memory, team: int, out: set[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Players to project for one team, by row and by ESPN id."""
    ids = {spot: pid for pid, spot in store.index.items()}
    roster, ready = store.expected(store.team_spot(team))
    minutes = store.load(roster)[:, 0]
    names = np.array([ids[s] for s in roster], dtype=int)
    healthy = ~np.isin(names, list(out))
    back = ~ready & (minutes >= RETURNING_MINUTES)
    keep = healthy & (ready | back)
    return roster[keep], names[keep]


def _playoffs(date: str) -> float:
    """Whether a date falls in the playoffs."""
    day = pd.Timestamp(date)
    late = day.month != PLAYOFF_MONTHS[0] or day.day >= PLAYOFF_START
    return float(day.month in PLAYOFF_MONTHS and late)


def _blank_game(
    fixture: Fixture, names: list[np.ndarray], places: list[np.ndarray]
) -> Game:
    """A game that has not been played yet."""
    size = sum(len(n) for n in names)
    return Game(
        day=float((pd.Timestamp(fixture.date) - EPOCH).days),
        season=fixture.season,
        teams=(fixture.home, fixture.away),
        home=0,
        players=np.concatenate(names),
        side=np.repeat([0, 1], [len(n) for n in names]),
        position=np.concatenate(places),
        ready=np.ones(size, bool),
        minutes=np.zeros(size),
        started=np.zeros(size),
        plus_minus=np.zeros(size),
        counts=np.zeros((size, len(NAMES))),
        margin=0.0,
    )


def matchups(
    store: Memory, games: list[Fixture], out: set[int]
) -> list[Matchup]:
    """Work out who should suit up in each game."""
    found = []
    for fixture in games:
        pair = [fixture.home, fixture.away]
        for team in pair:
            store.open_season(store.team_spot(team), fixture.season)
        sides = [_side(store, team, out) for team in pair]
        spots, names = [s[0] for s in sides], [s[1] for s in sides]
        if not all(len(n) for n in names):
            continue
        places = [store.players.position[s].astype(int) for s in spots]
        game = _blank_game(fixture, names, places)
        found.append(Matchup(fixture, game, (spots[0], spots[1])))
    return found


def describe(
    store: Memory,
    pairs: list[Matchup],
    lines: dict[int, tuple[float, float]],
) -> pd.DataFrame:
    """Build the models' inputs for a day's players, one row each."""
    tables, facts = [], []
    for pair in pairs:
        fixture, game = pair.fixture, pair.game
        tables.append(store.describe(game, pair.spots))
        spread, total = lines.get(fixture.game_id, (np.nan, np.nan))
        facts.append(
            pd.DataFrame(
                {
                    "game_id": fixture.game_id,
                    "pid": game.players,
                    "spread": np.where(game.side == 0, spread, -spread),
                    "total": total,
                    "month": pd.Timestamp(fixture.date).month,
                    "playoff": _playoffs(fixture.date),
                }
            )
        )
    if not tables:
        return pd.DataFrame()
    context = pd.concat(facts, ignore_index=True)
    table = pd.DataFrame(np.vstack(tables), columns=memory.feature_names())
    return complete(table, context).assign(
        game_id=context.game_id, pid=context.pid
    )


def project(
    projector: Projector, table: pd.DataFrame
) -> dict[tuple[int, int], dict[str, float]]:
    """Expected minutes and stats for each player, by game and player."""
    if table.empty:
        return {}
    keys = list(zip(table.game_id.astype(int), table.pid.astype(int)))
    means = projector.project(table.drop(columns=["game_id", "pid"]))
    return dict(zip(keys, means.to_dict("records")))
