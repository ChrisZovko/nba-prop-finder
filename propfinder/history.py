"""Read box scores in the shape the player memory needs."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from propfinder.memory import EPOCH
from propfinder.records import COUNTS, POSITIONS, Game
from propfinder.stats import SUMS, add_up

COLUMNS = (
    "game_id",
    "season",
    "season_type",
    "game_date",
    "game_date_time",
    "athlete_id",
    "athlete_display_name",
    "athlete_position_abbreviation",
    "team_id",
    "team_abbreviation",
    "opponent_team_id",
    "home_away",
    "minutes",
    "reason",
    "starter",
    "plus_minus",
    "rebounds",
    "team_score",
    "opponent_team_score",
)
REAL_TEAMS = 100
HEALTHY = "COACH"
OFFENSIVE_SHARE = 0.25
USUAL_MARGIN = 10.0


def read_season(path: Path) -> pd.DataFrame:
    """Load one season, keeping players who dressed but did not play."""
    wanted = [*COLUMNS, *COUNTS.values()]
    raw = pd.read_parquet(path).reindex(columns=wanted)
    raw = raw[raw.athlete_id.notna() & (raw.team_id < REAL_TEAMS)].copy()
    raw = raw[raw.groupby("game_id").team_id.transform("nunique") == 2]
    numbers = ["minutes", "plus_minus", "rebounds", *COUNTS.values()]
    raw[numbers] = raw[numbers].apply(pd.to_numeric, errors="coerce")
    split = raw.offensive_rebounds.isna() & raw.rebounds.notna()
    for column, share in (
        ("offensive_rebounds", OFFENSIVE_SHARE),
        ("defensive_rebounds", 1 - OFFENSIVE_SHARE),
    ):
        raw.loc[split, column] = raw.rebounds[split] * share
    raw[numbers] = raw[numbers].fillna(0)
    raw["athlete_id"] = raw.athlete_id.astype(int)
    order = ["game_date_time", "game_id", "team_id"]
    return raw.sort_values(order, kind="stable", ignore_index=True)


def position_codes(positions: pd.Series) -> np.ndarray:
    """Turn guard, forward and center labels into 0, 1 and 2."""
    last = positions.fillna("F").str[-1]
    return last.map(POSITIONS).fillna(POSITIONS["F"]).to_numpy(int)


def available(season: pd.DataFrame) -> np.ndarray:
    """Players who took part, or sat only because the coach said so.

    Counting just those who played would give away blowouts, when the end
    of the bench gets in.
    """
    reason = season.reason.fillna("").astype(str).str.upper()
    choice = (reason == "") | reason.str.contains(HEALTHY)
    return (choice | (season.minutes > 0)).to_numpy()


def day_number(dates: pd.Series) -> np.ndarray:
    """Count days since a fixed date."""
    return (pd.to_datetime(dates) - EPOCH).dt.days.to_numpy(float)


def each_game(season: pd.DataFrame) -> Iterator[tuple[slice, Game]]:
    """Yield every game in order, with the rows it came from."""
    ids = season.game_id.to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    team = season.team_id.to_numpy(int)
    home = (season.home_away == "home").to_numpy()
    scores = season.team_score.astype(float)
    margin = (scores - season.opponent_team_score.astype(float)).abs()
    columns = {
        "players": season.athlete_id.to_numpy(int),
        "position": position_codes(season.athlete_position_abbreviation),
        "ready": available(season),
        "minutes": season.minutes.to_numpy(float),
        "started": season.starter.fillna(False).to_numpy(float),
        "plus_minus": season.plus_minus.to_numpy(float),
        "counts": season[list(COUNTS.values())].to_numpy(float),
    }
    days = day_number(season.game_date)
    gaps = margin.fillna(USUAL_MARGIN).to_numpy()
    years = season.season.to_numpy(int)
    for first, end in zip(starts, np.r_[starts[1:], len(ids)]):
        rows = slice(int(first), int(end))
        pair = (int(team[first]), int(team[end - 1]))
        yield (
            rows,
            Game(
                day=days[first],
                season=int(years[first]),
                teams=pair,
                home=int(home[end - 1]),
                side=(team[rows] == pair[1]).astype(int),
                margin=float(gaps[first]),
                **{k: v[rows] for k, v in columns.items()},
            ),
        )


def tidy(season: pd.DataFrame) -> pd.DataFrame:
    """One row per player who took the court, with every stat we track."""
    played = season[season.minutes > 0]
    counts = {name: played[column] for name, column in COUNTS.items()}
    out = pd.DataFrame(
        {
            "game_id": played.game_id.astype(int),
            "date": pd.to_datetime(played.game_date).dt.strftime("%Y-%m-%d"),
            "pid": played.athlete_id,
            "name": played.athlete_display_name,
            "team": played.team_abbreviation,
            **counts,
        }
    )
    for name, parts in SUMS.items():
        out[name] = add_up(out, parts)
    return out.reset_index(drop=True)
