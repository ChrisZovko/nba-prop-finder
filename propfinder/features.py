"""Turn box scores into pre-game features for every player-game.

Every feature uses only games played before the one being described, so
the same code serves back-testing and tonight's board.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

BASE_STATS: dict[str, str] = {
    "PTS": "points",
    "REB": "rebounds",
    "AST": "assists",
    "FG3M": "three_point_field_goals_made",
    "STL": "steals",
    "BLK": "blocks",
    "TOV": "turnovers",
}
COMBOS: dict[str, tuple[str, ...]] = {
    "PRA": ("PTS", "REB", "AST"),
    "PR": ("PTS", "REB"),
    "PA": ("PTS", "AST"),
    "RA": ("REB", "AST"),
    "STOCKS": ("STL", "BLK"),
}
STATS: tuple[str, ...] = (*BASE_STATS, *COMBOS)

GROUPS_BY_POSITION = {"C": "C", "PF": "F", "SF": "F", "F": "F"}
FULL_LOAD_MINUTES = 38.0
ROTATION_MINUTES = 12.0
ROTATION_WINDOW = 10
MIN_GAMES = 8
RECENT_DECAY = 0.85
OPPONENT_PRIOR_GAMES = 10


def _number(column: pd.Series) -> pd.Series:
    """Read a text column such as "+7" as numbers, blanks as zero."""
    text = column.astype(str).str.replace("+", "", regex=False)
    return pd.to_numeric(text, errors="coerce").fillna(0.0)


def load_games(path: str) -> pd.DataFrame:
    """Load one season of box scores and add tidy stat columns.

    Args:
        path: Parquet file of player box scores.

    Returns:
        Regular-season and playoff rows for players who took the court.
    """
    raw = pd.read_parquet(path)
    raw = raw[raw.athlete_id.notna()]
    raw = raw[(raw.season_type != 5) & (raw.minutes.fillna(0) > 0)].copy()
    teams = raw.groupby("game_id").team_id.transform("nunique")
    raw = raw[(teams == 2) & (raw.team_id < 100)]
    out = pd.DataFrame(
        {
            "game_id": raw.game_id.astype(int),
            "date": pd.to_datetime(raw.game_date),
            "pid": raw.athlete_id.astype(int),
            "name": raw.athlete_display_name,
            "pos": raw.athlete_position_abbreviation,
            "team": raw.team_abbreviation,
            "opp": raw.opponent_team_abbreviation,
            "home": (raw.home_away == "home").astype(int),
            "min": raw.minutes.astype(float),
            "fga": raw.field_goals_attempted.astype(float),
            "fg3a": raw.three_point_field_goals_attempted.astype(float),
            "fta": raw.free_throws_attempted.astype(float),
            "start": raw.starter.astype(float),
            "pf": raw.fouls.astype(float),
            "pm": _number(raw.plus_minus),
            "scored": _number(raw.team_score),
            "conceded": _number(raw.opponent_team_score),
        }
    )
    for stat, column in BASE_STATS.items():
        out[stat] = raw[column].astype(float)
    for stat, parts in COMBOS.items():
        out[stat] = out[list(parts)].sum(axis=1)
    return out.sort_values(["date", "game_id", "pid"], ignore_index=True)


class SeasonState:
    """Running season totals, updated one game day at a time."""

    def __init__(self) -> None:
        self.logs: dict[int, list[dict]] = defaultdict(list)
        self.team_games: dict[str, list[dict]] = defaultdict(list)
        self.allowed: dict[str, list[np.ndarray]] = defaultdict(list)
        self.current_team: dict[int, str] = {}
        self.group: dict[int, str] = {}

    def rotation(self, team: str) -> dict[int, dict[str, float]]:
        """Return regulars from a team's recent games with their averages."""
        recent = self.team_games[team][-ROTATION_WINDOW:]
        seen = {pid for game in recent for pid in game["players"]}
        regulars = {}
        for pid in seen:
            if self.current_team.get(pid) != team:
                continue
            log = self.logs[pid]
            minutes = float(np.mean([g["min"] for g in log]))
            if minutes >= ROTATION_MINUTES:
                regulars[pid] = {
                    "min": minutes,
                    **{s: float(np.mean([g[s] for g in log])) for s in STATS},
                }
        return regulars

    def opponent_factor(self, team: str) -> np.ndarray:
        """Return stats allowed by a team relative to the league average."""
        rows = [r for games in self.allowed.values() for r in games]
        if not rows:
            return np.ones(len(STATS))
        league = np.mean(rows, axis=0)
        mine = self.allowed[team]
        weight = len(mine) / (len(mine) + OPPONENT_PRIOR_GAMES)
        mean = np.mean(mine, axis=0) if mine else league
        return 1 + weight * (mean / league - 1)

    def missing_history(
        self, pid: int, team: str, regulars: dict[int, dict[str, float]]
    ) -> dict[str, float]:
        """Average production absent from the games this player played."""
        totals = dict.fromkeys(("min", "same", *STATS), 0.0)
        games = [g for g in self.team_games[team] if pid in g["players"]]
        if not games:
            return totals
        for mate, avg in regulars.items():
            if mate == pid:
                continue
            share = np.mean([mate not in g["players"] for g in games])
            for key in ("min", *STATS):
                totals[key] += share * avg[key]
            if self.group[mate] == self.group[pid]:
                totals["same"] += share * avg["min"]
        return totals

    def add_day(self, day: pd.DataFrame) -> None:
        """Fold a finished day of games into the running totals."""
        columns = ["game_id", "date", "opp", "home", "min", "fga", *STATS]
        for row in day.to_dict("records"):
            self.logs[row["pid"]].append(
                {**{c: row[c] for c in columns}, "team": row["team"]}
            )
            self.current_team[row["pid"]] = row["team"]
            self.group[row["pid"]] = position_group(row["pos"])
        for (gid, team), rows in day.groupby(["game_id", "team"]):
            self.team_games[team].append(
                {
                    "game_id": gid,
                    "date": rows.date.iloc[0],
                    "players": set(rows.pid),
                }
            )
            opponent = rows.opp.iloc[0]
            self.allowed[opponent].append(
                rows[list(STATS)].sum().to_numpy(float)
            )


def position_group(position: str) -> str:
    """Sort a listed position into guards, forwards or centers."""
    return GROUPS_BY_POSITION.get(position, "G")


def ewma(values: list[float], decay: float = RECENT_DECAY) -> float:
    """Average that counts recent games more."""
    weights = decay ** np.arange(len(values) - 1, -1, -1)
    return float(np.dot(weights, values) / weights.sum())


def context(
    state: SeasonState,
    pid: int,
    team: str,
    absent: set[int],
    regulars: dict[int, dict[str, float]],
) -> dict[str, float]:
    """Return how much more production is missing tonight than usual."""
    usual = state.missing_history(pid, team, regulars)
    tonight = dict.fromkeys(usual, 0.0)
    for mate in absent:
        if mate != pid and mate in regulars:
            for key in ("min", *STATS):
                tonight[key] += regulars[mate][key]
            if state.group[mate] == state.group[pid]:
                tonight["same"] += regulars[mate]["min"]
    return {key: tonight[key] - usual[key] for key in usual}


def build_rows(games: pd.DataFrame) -> pd.DataFrame:
    """Replay a season and record features before each player-game."""
    state = SeasonState()
    rows: list[dict] = []
    for date, day in games.groupby("date", sort=True):
        factors = {t: state.opponent_factor(t) for t in day.opp.unique()}
        for (_, team), side in day.groupby(["game_id", "team"]):
            regulars = state.rotation(team)
            absent = set(regulars) - set(side.pid)
            for row in side.to_dict("records"):
                log = state.logs[row["pid"]]
                if len(log) < MIN_GAMES:
                    continue
                gap = context(state, row["pid"], team, absent, regulars)
                rows.append(
                    feature_row(row, log, gap, factors[row["opp"]], date)
                )
        state.add_day(day)
    return pd.DataFrame(rows)


def feature_row(
    row: dict,
    log: list[dict],
    gap: dict[str, float],
    factor: np.ndarray,
    date: pd.Timestamp,
) -> dict:
    """Assemble one training row."""
    minutes = [g["min"] for g in log]
    out = {
        "pid": row["pid"],
        "name": row["name"],
        "date": date,
        "n": len(log),
        "home": row["home"],
        "b2b": int((date - log[-1]["date"]).days <= 1),
        "min": row["min"],
        "min_mean": float(np.mean(minutes)),
        "min_recent": ewma(minutes),
        "gap_min": gap["min"],
        "gap_same": gap["same"],
        "min_last": minutes[-1],
    }
    for i, stat in enumerate(STATS):
        values = [g[stat] for g in log]
        out[f"{stat}"] = row[stat]
        out[f"{stat}_mean"] = float(np.mean(values))
        out[f"{stat}_recent"] = ewma(values)
        out[f"{stat}_var"] = float(np.var(values, ddof=1))
        out[f"{stat}_gap"] = gap[stat]
        out[f"{stat}_opp"] = float(factor[i])
        out[f"{stat}_values"] = values
    return out
