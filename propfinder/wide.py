"""A wider set of pre-game inputs, for the machine-learned projections.

Adds shooting volume, starts, streaks, rest, rotation depth, team
scoring and what each opponent allows by position.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from propfinder.features import (
    BASE_STATS,
    MIN_GAMES,
    SeasonState,
    context,
    feature_row,
    position_group,
)

TRACKED = ("min", "fga", "fg3a", "fta", "start", "pf", "pm", *BASE_STATS)
PER_MINUTE = ("fga", "fg3a", "fta", *BASE_STATS)
SPOTS = ("PG", "SG", "SF", "PF", "C")
GROUPS = ("G", "F", "C")
TEAM_WINDOW = 15
POSITION_PRIOR_GAMES = 12
LEAGUE_POINTS = 113.0
MAX_TEAM_REST = 5
MAX_REST = 8


class WideState:
    """Season totals for the extra inputs."""

    def __init__(self) -> None:
        self.season = SeasonState()
        self.logs: dict[int, list[list[float]]] = defaultdict(list)
        self.scores: dict[str, list[tuple]] = defaultdict(list)
        self.allowed: dict[tuple, list[np.ndarray]] = defaultdict(list)

    def add_day(self, day: pd.DataFrame) -> None:
        """Fold a finished day into the totals."""
        self.season.add_day(day)
        for row in day.to_dict("records"):
            self.logs[row["pid"]].append([row[c] for c in TRACKED])
        for (_, team), side in day.groupby(["game_id", "team"]):
            first = side.iloc[0]
            self.scores[team].append(
                (first.scored, first.conceded, first.date)
            )
        groups = day.assign(group=day.pos.map(position_group))
        for (_, opp, group), side in groups.groupby(
            ["game_id", "opp", "group"]
        ):
            self.allowed[(opp, group)].append(
                side[list(BASE_STATS)].sum().to_numpy(float)
            )

    def league_by_group(self) -> dict[str, np.ndarray]:
        """League-average output allowed to each position group."""
        out = {}
        for group in GROUPS:
            rows = [
                r
                for (_, g), games in self.allowed.items()
                for r in games
                if g == group
            ]
            out[group] = (
                np.mean(rows, axis=0) if rows else np.ones(len(BASE_STATS))
            )
        return out


def _weighted(log: np.ndarray, decay: float) -> np.ndarray:
    """Average each column, counting recent games more."""
    weights = decay ** np.arange(len(log) - 1, -1, -1)
    return (weights[:, None] * log).sum(axis=0) / weights.sum()


def _history(log: np.ndarray) -> dict[str, float]:
    """Summaries of one player's own season."""
    views = {
        "m": log.mean(axis=0),
        "e": _weighted(log, 0.9),
        "f": _weighted(log, 0.6),
        "l": log[-1],
        "s": log.std(axis=0),
    }
    out = {
        f"{prefix}_{column}": float(values[i])
        for prefix, values in views.items()
        for i, column in enumerate(TRACKED)
    }
    minutes = log[:, 0]
    for column in PER_MINUTE:
        total = log[:, TRACKED.index(column)].sum()
        out[f"pm_{column}"] = float(total / minutes.sum() * 36)
    return out | {
        "med_min": float(np.median(minutes)),
        "max5_min": float(minutes[-5:].max()),
        "min5_min": float(minutes[-5:].min()),
        "st5": float(log[-5:, TRACKED.index("start")].mean()),
    }


def _team_view(
    state: WideState, team: str, opp: str, date: pd.Timestamp
) -> dict[str, float]:
    """Scoring level and rest for both teams."""
    out = {}
    for prefix, name in (("t", team), ("o", opp)):
        games = state.scores[name][-TEAM_WINDOW:]
        out[f"{prefix}_pts"] = (
            float(np.mean([g[0] for g in games])) if games else LEAGUE_POINTS
        )
        out[f"{prefix}_all"] = (
            float(np.mean([g[1] for g in games])) if games else LEAGUE_POINTS
        )
        out[f"{prefix}_rest"] = (
            min(MAX_TEAM_REST, (date - games[-1][2]).days)
            if games
            else MAX_TEAM_REST
        )
    return out


def _depth(
    state: SeasonState,
    pid: int,
    minutes: float,
    regulars: dict[int, dict[str, float]],
    absent: set[int],
) -> dict[str, float]:
    """Where a player sits among the teammates available tonight."""
    here = {k: v for k, v in regulars.items() if k not in absent}
    others = {k: v for k, v in here.items() if k != pid}
    group = state.group[pid]
    ahead = [k for k, v in others.items() if v["min"] > minutes]
    return {
        "rank_min": 1 + len(ahead),
        "rank_grp": 1 + sum(state.group[k] == group for k in ahead),
        "av_min": sum(v["min"] for v in here.values()),
        "av_pts": sum(v["PTS"] for v in others.values()),
        "av_ast": sum(v["AST"] for v in others.values()),
        "av_reb": sum(v["REB"] for v in others.values()),
        "out_n": len(absent),
        "out_star": max((regulars[m]["PTS"] for m in absent), default=0.0),
    }


def _matchup(
    state: WideState, opp: str, group: str, league: dict[str, np.ndarray]
) -> dict[str, float]:
    """What tonight's opponent allows to this position group."""
    games = state.allowed.get((opp, group), [])
    normal = np.maximum(league[group], 0.1)
    mean = np.mean(games, axis=0) if games else league[group]
    weight = len(games) / (len(games) + POSITION_PRIOR_GAMES)
    factor = 1 + weight * (mean / normal - 1)
    return {f"po_{s}": float(factor[i]) for i, s in enumerate(BASE_STATS)}


def _schedule(
    log: list[dict], team: str, now: str | None, date: pd.Timestamp
) -> dict[str, float]:
    """Rest, workload and whether the player changed teams."""
    return {
        "rest": min(MAX_REST, (date - log[-1]["date"]).days),
        "g7": sum((date - g["date"]).days <= 7 for g in log[-6:]),
        "days": (date - log[0]["date"]).days,
        "same_team": int(log[-1]["team"] == team),
        "late": int(now != team),
    }


def day_rows(
    state: WideState, day: pd.DataFrame, date: pd.Timestamp
) -> list[dict]:
    """Describe everyone playing on one day, before it is played."""
    season = state.season
    league = state.league_by_group()
    factors = {t: season.opponent_factor(t) for t in day.opp.unique()}
    rows = []
    for (_, team), side in day.groupby(["game_id", "team"]):
        opp = side.opp.iloc[0]
        regulars = season.rotation(team)
        absent = set(regulars) - set(side.pid)
        teams = _team_view(state, team, opp, date)
        for row in side.to_dict("records"):
            pid = row["pid"]
            log = season.logs[pid]
            if len(log) < MIN_GAMES:
                continue
            gap = context(season, pid, team, absent, regulars)
            base = feature_row(row, log, gap, factors[opp], date)
            group = position_group(row["pos"])
            spot = SPOTS.index(row["pos"]) if row["pos"] in SPOTS else -1
            rows.append(
                base
                | _history(np.array(state.logs[pid], dtype=float))
                | {"grp": GROUPS.index(group), "pos_c": spot}
                | _matchup(state, opp, group, league)
                | _schedule(log, team, season.current_team.get(pid), date)
                | _depth(season, pid, base["min_mean"], regulars, absent)
                | teams
                | {"game_id": row["game_id"]}
            )
    return rows


def build_wide_rows(games: pd.DataFrame) -> pd.DataFrame:
    """Replay a season and record the wide inputs for each player-game."""
    state, rows = WideState(), []
    for date, day in games.groupby("date", sort=True):
        rows += day_rows(state, day, date)
        state.add_day(day)
    return pd.DataFrame(rows)


def tonight_rows(
    games: pd.DataFrame, slate: list[dict], date: str, out: set[int]
) -> pd.DataFrame:
    """Describe tonight's players, given who is expected to miss out."""
    state = WideState()
    before = games[games.date < date]
    for _, day in before.groupby("date", sort=True):
        state.add_day(day)
    latest = before.drop_duplicates("pid", keep="last")
    latest = latest[~latest.pid.isin(out)]
    sides = []
    for game in slate:
        for team, opp, home in (
            (game["home"], game["away"], 1),
            (game["away"], game["home"], 0),
        ):
            sides.append(
                latest[latest.team == team].assign(
                    game_id=game["id"], opp=opp, home=home
                )
            )
    if not sides:
        return pd.DataFrame()
    when = pd.Timestamp(date)
    day = pd.concat(sides, ignore_index=True).assign(date=when)
    return pd.DataFrame(day_rows(state, day, when))
