"""The running numbers a player memory keeps, and one game's box score."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np

COUNTS: dict[str, str] = {
    "PTS": "points",
    "FGM": "field_goals_made",
    "FGA": "field_goals_attempted",
    "FG3M": "three_point_field_goals_made",
    "FG3A": "three_point_field_goals_attempted",
    "FTM": "free_throws_made",
    "FTA": "free_throws_attempted",
    "OREB": "offensive_rebounds",
    "DREB": "defensive_rebounds",
    "AST": "assists",
    "STL": "steals",
    "BLK": "blocks",
    "TOV": "turnovers",
    "PF": "fouls",
}
NAMES = tuple(COUNTS)
SPOT = {name: place for place, name in enumerate(NAMES)}
POSITIONS = {"G": 0, "F": 1, "C": 2}

HALF_LIVES = (2, 5, 12, 30, 90)
TEAM_HALF_LIVES = (6, 20, 50)
NEVER = -9999.0
PLAYERS, TEAMS = 6000, 80
FACED = ("PTS", "REB", "AST", "FG3M")


@dataclass
class Game:
    """One game's box score, or the parts known before it is played."""

    day: float
    season: int
    teams: tuple[int, int]
    home: int
    players: np.ndarray
    side: np.ndarray
    position: np.ndarray
    ready: np.ndarray
    minutes: np.ndarray
    started: np.ndarray
    plus_minus: np.ndarray
    counts: np.ndarray
    margin: float


@dataclass
class PlayerBook:
    """Running numbers for every player, one row each."""

    sums: np.ndarray = field(
        default_factory=partial(
            np.zeros, (PLAYERS, len(HALF_LIVES), len(NAMES))
        )
    )
    minutes: np.ndarray = field(
        default_factory=partial(np.zeros, (PLAYERS, len(HALF_LIVES)))
    )
    games: np.ndarray = field(
        default_factory=partial(np.zeros, (PLAYERS, len(HALF_LIVES)))
    )
    squares: np.ndarray = field(default_factory=partial(np.zeros, PLAYERS))
    starts: np.ndarray = field(default_factory=partial(np.zeros, (PLAYERS, 2)))
    last_start: np.ndarray = field(default_factory=partial(np.zeros, PLAYERS))
    career: np.ndarray = field(
        default_factory=partial(np.zeros, (PLAYERS, len(NAMES)))
    )
    career_minutes: np.ndarray = field(
        default_factory=partial(np.zeros, PLAYERS)
    )
    career_games: np.ndarray = field(
        default_factory=partial(np.zeros, PLAYERS)
    )
    season: np.ndarray = field(
        default_factory=partial(np.full, PLAYERS, NEVER)
    )
    season_games: np.ndarray = field(
        default_factory=partial(np.zeros, PLAYERS)
    )
    season_minutes: np.ndarray = field(
        default_factory=partial(np.zeros, PLAYERS)
    )
    team: np.ndarray = field(default_factory=partial(np.full, PLAYERS, NEVER))
    team_games: np.ndarray = field(default_factory=partial(np.zeros, PLAYERS))
    last_day: np.ndarray = field(
        default_factory=partial(np.full, PLAYERS, NEVER)
    )
    last_game: np.ndarray = field(
        default_factory=partial(np.full, PLAYERS, NEVER)
    )
    last_ready: np.ndarray = field(
        default_factory=partial(np.full, PLAYERS, NEVER)
    )
    ready_games: np.ndarray = field(default_factory=partial(np.zeros, PLAYERS))
    ready_minutes: np.ndarray = field(
        default_factory=partial(np.zeros, PLAYERS)
    )
    lately: np.ndarray = field(
        default_factory=partial(np.full, (PLAYERS, 5), np.nan)
    )
    margins: np.ndarray = field(
        default_factory=partial(np.zeros, (PLAYERS, 3))
    )
    since_return: np.ndarray = field(
        default_factory=partial(np.full, PLAYERS, 30.0)
    )
    absence: np.ndarray = field(default_factory=partial(np.zeros, PLAYERS))
    faced: np.ndarray = field(
        default_factory=partial(np.zeros, (PLAYERS, len(FACED)))
    )
    faced_games: np.ndarray = field(default_factory=partial(np.zeros, PLAYERS))
    plus_minus: np.ndarray = field(
        default_factory=partial(np.zeros, (PLAYERS, 2))
    )
    foul_trouble: np.ndarray = field(
        default_factory=partial(np.zeros, PLAYERS)
    )
    position: np.ndarray = field(default_factory=partial(np.zeros, PLAYERS))


@dataclass
class TeamBook:
    """Running numbers for every team, one row each."""

    made: np.ndarray = field(
        default_factory=partial(
            np.zeros, (TEAMS, len(TEAM_HALF_LIVES), len(NAMES))
        )
    )
    allowed: np.ndarray = field(
        default_factory=partial(
            np.zeros, (TEAMS, len(TEAM_HALF_LIVES), len(NAMES))
        )
    )
    games: np.ndarray = field(
        default_factory=partial(np.zeros, (TEAMS, len(TEAM_HALF_LIVES)))
    )
    pace: np.ndarray = field(
        default_factory=partial(np.zeros, (TEAMS, len(TEAM_HALF_LIVES)))
    )
    points: np.ndarray = field(
        default_factory=partial(np.zeros, (TEAMS, len(TEAM_HALF_LIVES)))
    )
    season: np.ndarray = field(default_factory=partial(np.full, TEAMS, NEVER))
    season_games: np.ndarray = field(default_factory=partial(np.zeros, TEAMS))
    played: np.ndarray = field(default_factory=partial(np.zeros, TEAMS))
    days: np.ndarray = field(
        default_factory=partial(np.full, (TEAMS, 8), NEVER)
    )
    extra: np.ndarray = field(
        default_factory=partial(np.zeros, (TEAMS, 4, len(NAMES)))
    )
    normal: np.ndarray = field(
        default_factory=partial(np.zeros, (TEAMS, 4, len(NAMES)))
    )
    absent: np.ndarray = field(default_factory=partial(np.zeros, (TEAMS, 4)))
    absent_games: np.ndarray = field(default_factory=partial(np.zeros, TEAMS))
