"""Call each game: the likely score, and who wins.

Every team carries ratings for offense, defense and pace, corrected for
the opponents it faced. The players expected to suit up then move them,
by what each of them usually does. The weights come from every season
since 2012, see `train.py`.

On 7,758 games from the 2021 to 2026 seasons these calls missed the
final margin by 10.8 points on average, against 10.6 for closing lines.
Betting where the two disagreed lost money, so the site shows them as
information and never as bets.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import norm

from propfinder.memory import LONG, RECENT, REGULATION, Memory
from propfinder.records import NAMES, NEVER, SPOT, TEAMS, Game

SPEEDS = np.array([0.02, 0.05, 0.10])
USUAL_SPEED = 1
EARLY_BOOST, EARLY_GAMES = 2.0, 6.0
PACE_BOOST = 1.5
HOME_SPEED, LEAGUE_HOME_SPEED, LEAGUE_SPEED = 0.01, 0.002, 0.004
SKILL_KEPT, PACE_KEPT = 0.7, 0.6
FEWEST_PLAYERS = 5
PADDING = 150.0
STEADY_GAMES = 4.0
MOST_REST = 4.0
EXTREME = 5.0
MARGIN_SPREAD = 12.5
BOOK_SHARE = 0.9

# What a typical player makes in 36 minutes, to steady small samples.
TYPICAL = {
    "PTS": 15.8,
    "FGM": 5.9,
    "FGA": 12.9,
    "FG3M": 1.3,
    "FG3A": 3.7,
    "FTM": 2.7,
    "FTA": 3.5,
    "OREB": 1.6,
    "DREB": 5.0,
    "AST": 3.5,
    "STL": 1.1,
    "BLK": 0.7,
    "TOV": 2.1,
    "PF": 3.0,
}

Lineups = tuple[np.ndarray, np.ndarray]


def _table() -> np.ndarray:
    return np.zeros((TEAMS, len(SPEEDS)))


@dataclass
class Ratings:
    """How good each team is, from its results and its opponents.

    `offense` and `defense` are points per 100 trips above the league.
    `league` holds points per 100 trips, trips a game and home edge.
    """

    offense: np.ndarray = field(default_factory=_table)
    defense: np.ndarray = field(default_factory=_table)
    pace: np.ndarray = field(
        default_factory=partial(np.full, (TEAMS, len(SPEEDS)), 96.0)
    )
    home: np.ndarray = field(default_factory=partial(np.zeros, TEAMS))
    season: np.ndarray = field(default_factory=partial(np.full, TEAMS, NEVER))
    games: np.ndarray = field(default_factory=partial(np.zeros, TEAMS))
    league: np.ndarray = field(
        default_factory=lambda: np.array([108.0, 96.0, 2.6])
    )

    def open_season(self, team: int, season: int) -> None:
        """Pull a team toward average when a new season starts."""
        if self.season[team] == season:
            return
        self.offense[team] *= SKILL_KEPT
        self.defense[team] *= SKILL_KEPT
        usual = self.league[1]
        self.pace[team] = usual + PACE_KEPT * (self.pace[team] - usual)
        self.season[team], self.games[team] = season, 0

    def observe(self, store: Memory, game: Game) -> None:
        """Learn from a final score."""
        pair = [store.team_spot(team) for team in game.teams]
        for team in pair:
            self.open_season(team, game.season)
        home, away = pair[game.home], pair[1 - game.home]
        totals = [
            game.counts[game.side == s].sum(0)
            for s in (game.home, 1 - game.home)
        ]
        trips = np.mean([_trips(box) for box in totals])
        if trips <= 0:
            return
        length = np.clip(game.minutes.sum() / 2 / REGULATION, 0.9, 1.6)
        scored = [100 * box[SPOT["PTS"]] / trips for box in totals]
        self._move(home, away, scored, trips / length)

    def _move(
        self, home: int, away: int, scored: list[float], pace: float
    ) -> None:
        """Shift both teams by how far the game was from expected."""
        level, _, edge = self.league
        young = np.exp(-min(self.games[home], self.games[away]) / EARLY_GAMES)
        speed = SPEEDS * (1 + EARLY_BOOST * young)
        for attack, guard, points, court in (
            (home, away, scored[0], edge / 2),
            (away, home, scored[1], -edge / 2),
        ):
            expected = level + self.offense[attack] + self.defense[guard]
            surprise = speed * (points - expected - court)
            self.offense[attack] += surprise
            self.defense[guard] += surprise
        drift = pace - (self.pace[home] + self.pace[away]) / 2
        for team in (home, away):
            self.pace[team] += PACE_BOOST * speed * drift
        gap = (self.offense[home] - self.defense[home])[USUAL_SPEED]
        gap -= (self.offense[away] - self.defense[away])[USUAL_SPEED]
        extra = scored[0] - scored[1] - gap - edge
        self.home[home] += HOME_SPEED * (extra - self.home[home])
        now = np.array([np.mean(scored), pace, edge + extra])
        speeds = [LEAGUE_SPEED, LEAGUE_SPEED, LEAGUE_HOME_SPEED]
        self.league += speeds * (now - self.league)
        self.games[[home, away]] += 1


def _trips(box: np.ndarray) -> float:
    """Estimate how many times a team had the ball."""
    used = box[SPOT["FGA"]] + 0.44 * box[SPOT["FTA"]] + box[SPOT["TOV"]]
    return float(used - box[SPOT["OREB"]])


def strength(store: Memory, team: int, who: np.ndarray) -> np.ndarray:
    """Sum up the players expected to suit up, weighted by minutes."""
    lineup, book = store.lineup(team, who), store.players
    who, usual = lineup["who"], np.maximum(lineup["load"][:, 0], 0.5)
    share = 5 * usual / usual.sum()
    typical = PADDING / 36 * np.array([TYPICAL[name] for name in NAMES])
    minutes = book.minutes[who, LONG][:, None] + PADDING
    rates = 36 * (book.sums[who, LONG] + typical) / minutes
    games = book.games[who, RECENT][:, None]
    steady = book.plus_minus[who] * games / (games + STEADY_GAMES)
    gone = lineup["out_load"][:, :2].sum(0)
    career = share @ np.log1p(book.career_minutes[who])
    facts = [len(who), usual.sum(), *gone, career]
    return np.concatenate([share @ rates, share @ steady, facts])


def _rest(store: Memory, team: int, day: float) -> np.ndarray:
    """Days off, and how crowded the last week has been."""
    days = store.teams.days[team]
    off = day - days[-1]
    busy = [(day - days <= span).sum() for span in (4, 7)]
    return np.array([min(off, MOST_REST), *busy, float(off == 1)])


def describe(
    store: Memory, ratings: Ratings, game: Game, lineups: Lineups
) -> tuple[np.ndarray, np.ndarray] | None:
    """Inputs for the margin and for the total, home team first.

    Args:
        store: Everything known about the players.
        ratings: Team ratings before the game.
        game: The game; only what is known beforehand is used.
        lineups: Rows of the players expected to suit up, in the order
            of `game.teams`.

    Returns:
        Two rows of inputs, or None if a lineup is too short to judge.
    """
    pair = [store.team_spot(team) for team in game.teams]
    for team in pair:
        store.open_season(team, game.season)
        ratings.open_season(team, game.season)
    order = (game.home, 1 - game.home)
    if min(len(lineups[s]) for s in order) < FEWEST_PLAYERS:
        return None
    ours, theirs = (strength(store, pair[s], lineups[s]) for s in order)
    fresh, tired = (_rest(store, pair[s], game.day) for s in order)
    home, away = (pair[s] for s in order)
    off, guard = ratings.offense, ratings.defense
    margin = [
        off[home] - off[away],
        guard[away] - guard[home],
        [ratings.league[2], ratings.home[home]],
        fresh - tired,
        ours - theirs,
    ]
    total = [
        off[home] + off[away],
        guard[home] + guard[away],
        ratings.pace[home] + ratings.pace[away],
        ratings.league[:2],
        [min(ratings.games[home], ratings.games[away])],
        fresh + tired,
        ours + theirs,
    ]
    return np.concatenate(margin), np.concatenate(total)


@dataclass(frozen=True)
class Rule:
    """A weighted sum of inputs on a common scale."""

    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    base: float

    def predict(self, rows: np.ndarray) -> np.ndarray:
        """Expected value for each row of inputs."""
        level = np.clip((rows - self.center) / self.scale, -EXTREME, EXTREME)
        return self.base + level @ self.weights


def fit(
    rows: np.ndarray, answers: np.ndarray, weights: np.ndarray, shrink: float
) -> Rule:
    """Ridge regression, with recent seasons counting for more."""
    center = np.average(rows, 0, weights)
    scale = np.sqrt(np.average((rows - center) ** 2, 0, weights)) + 1e-6
    level = (rows - center) / scale
    base = float(np.average(answers, weights=weights))
    bend = (level.T * weights) @ level + shrink * np.eye(rows.shape[1])
    pull = (level.T * weights) @ (answers - base)
    return Rule(center, scale, np.linalg.solve(bend, pull), base)


@dataclass(frozen=True)
class Call:
    """Our margin and total for one game, and the books' if posted."""

    margin: float
    total: float
    book_margin: float
    book_total: float

    def best(self) -> tuple[float, float]:
        """The most accurate mix: mostly the books, once they post."""
        pairs = (self.margin, self.book_margin), (self.total, self.book_total)
        mixed = [
            mine if np.isnan(book) else mine + BOOK_SHARE * (book - mine)
            for mine, book in pairs
        ]
        return mixed[0], mixed[1]

    def pack(self) -> dict:
        """Shape for the site: points, chance to win and both opinions."""
        margin, total = self.best()
        posted = not np.isnan(self.book_margin + self.book_total)
        books = [self.book_margin, self.book_total] if posted else None
        return {
            "home": round((total + margin) / 2, 1),
            "away": round((total - margin) / 2, 1),
            "win": round(float(norm.cdf(margin / MARGIN_SPREAD)), 3),
            "ours": [round(self.margin, 1), round(self.total, 1)],
            "books": books,
        }


@dataclass
class Caller:
    """The two rules, and the ratings they start from."""

    margin: Rule
    total: Rule
    ratings: Ratings

    def call(
        self,
        store: Memory,
        game: Game,
        lineups: Lineups,
        line: tuple[float, float],
        neutral: bool = False,
    ) -> Call | None:
        """Call one game. `line` is the home spread and the total."""
        inputs = describe(store, self.ratings, game, lineups)
        if inputs is None:
            return None
        margin = float(self.margin.predict(inputs[0]))
        if neutral:
            margin -= float(self.ratings.league[2])
        return Call(
            margin, float(self.total.predict(inputs[1])), -line[0], line[1]
        )


def save(caller: Caller, path: Path) -> None:
    """Write the rules and ratings to one file."""
    data = {}
    for name in ("margin", "total", "ratings"):
        part = getattr(caller, name)
        for item in fields(part):
            data[f"{name}_{item.name}"] = np.asarray(getattr(part, item.name))
    np.savez_compressed(path, **data)


def load(path: Path) -> Caller:
    """Read the rules and ratings back."""
    with np.load(path) as data:

        def part(name: str, kind: type) -> Rule | Ratings:
            names = [item.name for item in fields(kind)]
            return kind(**{n: data[f"{name}_{n}"] for n in names})

        return Caller(
            part("margin", Rule), part("total", Rule), part("ratings", Ratings)
        )
