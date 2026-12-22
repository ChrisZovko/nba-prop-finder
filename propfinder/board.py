"""Build data.json, the single file the website reads."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from propfinder.features import (
    BASE_STATS,
    MIN_GAMES,
    STATS,
    SeasonState,
    ewma,
)
from propfinder.model import MINUTES_KEY, StatModel, room
from propfinder.odds import Price, clean_name
from propfinder.pickem import KINDS

RESULT_DAYS = 7
RESULT_STATS = [*STATS, *(k for k in KINDS if k not in STATS)]
OUT_STATUSES = {"out", "doubtful"}
MIN_SPLIT_GAMES = 2


@dataclass(frozen=True)
class Season:
    """Box scores for the board, the schedule, and every tracked stat."""

    games: pd.DataFrame
    schedule: pd.DataFrame
    box: pd.DataFrame


def replay(games: pd.DataFrame) -> SeasonState:
    """Fold a whole season into one state object."""
    state = SeasonState()
    for _, day in games.groupby("date", sort=True):
        state.add_day(day)
    return state


def slate(schedule: pd.DataFrame, date: str) -> list[dict]:
    """List one day's games in tip-off order."""
    day = schedule[schedule.game_date.astype(str) == date]
    games = [
        {
            "id": int(row.game_id),
            "away": row.away_abbreviation,
            "home": row.home_abbreviation,
            "tip": pd.Timestamp(row.game_date_time).isoformat(),
        }
        for row in day.itertuples()
    ]
    return sorted(games, key=lambda g: (g["tip"], g["id"]))


def _splits(
    state: SeasonState, pid: int, team: str, mates: list[int]
) -> dict[int, list[int]]:
    """Find which of a player's games each teammate missed."""
    team_games = {g["game_id"]: g["players"] for g in state.team_games[team]}
    out = {}
    for mate in mates:
        if mate == pid:
            continue
        missed = [
            i
            for i, game in enumerate(state.logs[pid])
            if game["game_id"] in team_games
            and mate not in team_games[game["game_id"]]
        ]
        if len(missed) >= MIN_SPLIT_GAMES:
            out[mate] = missed
    return out


def _player(
    state: SeasonState,
    pid: int,
    info: dict,
    game: dict,
    models: dict[str, StatModel],
    date: str,
) -> dict:
    """Describe one player: history plus the pieces of the projection."""
    log, team = state.logs[pid], info["team"]
    minutes = [g["min"] for g in log]
    home = int(team == game["home"])
    opponent = game["away"] if home else game["home"]
    factor = state.opponent_factor(opponent)
    rested = (pd.Timestamp(date) - log[-1]["date"]).days > 1
    regulars = state.rotation(team)
    usual = state.missing_history(pid, team, regulars)
    average, recent = float(np.mean(minutes)), ewma(minutes)
    v, free = models[MINUTES_KEY].weights, float(room(np.array(recent)))
    habit = (
        v[0] * average
        + v[1] * (recent - average)
        + v[2] * (minutes[-1] - recent)
        + v[7] * free
        + v[8] * (0 if rested else 1)
        + v[9]
    )
    parts = {}
    for i, stat in enumerate(STATS):
        values = [g[stat] for g in log]
        mean, w = float(np.mean(values)), models[stat].weights
        parts[stat] = [
            w[0] * mean + w[7],
            w[1] * (ewma(values) - mean),
            w[2] * mean,
            w[4] * mean * (float(factor[i]) - 1),
            w[5] * mean * home,
            w[6] * mean * (0 if rested else 1),
        ]
    return {
        "id": pid,
        "name": info["name"],
        "pos": info["pos"],
        "team": team,
        "opp": opponent,
        "home": home,
        "game": game["id"],
        "rest": int(rested),
        "status": info["status"],
        "regular": pid in regulars,
        "group": state.group[pid],
        "min": round(average, 3),
        "minHabit": round(habit, 3),
        "room": round(free, 4),
        "usualMin": [round(usual["min"], 3), round(usual["same"], 3)],
        "avg": [round(float(np.mean([g[s] for g in log])), 3) for s in STATS],
        "usual": [round(usual[s], 3) for s in STATS],
        "oppFactor": [round(float(f), 3) for f in factor],
        "parts": {s: [round(p, 3) for p in v] for s, v in parts.items()},
        "log": [
            [
                g["date"].strftime("%m-%d"),
                g["opp"],
                g["home"],
                int(g["min"]),
                *[int(g[s]) for s in BASE_STATS],
            ]
            for g in log
        ],
        "without": _splits(state, pid, team, list(regulars)),
    }


def build(
    season: Season,
    date: str,
    prices: list[Price],
    injuries: list[dict],
    models: dict[str, StatModel],
    notes: dict,
    learned: dict[int, dict[str, list[float]]],
) -> dict:
    """Assemble everything the website needs for one date.

    `learned` holds each player's projection and spread for every stat.
    """
    games, schedule = season.games, season.schedule
    before = games[games.date < date]
    state = replay(before)
    today = slate(schedule, date)
    by_team = {t: g for g in today for t in (g["home"], g["away"])}
    status = {clean_name(row["name"]): row["status"] for row in injuries}
    latest = before.drop_duplicates("pid", keep="last").set_index("pid")
    priced = {p.pid for p in prices}
    players = []
    for pid, row in latest.iterrows():
        team = row.team
        if team not in by_team or len(state.logs[pid]) < MIN_GAMES:
            continue
        regular = pid in state.rotation(team)
        if pid not in priced and not regular:
            continue
        info = {
            "name": row["name"],
            "pos": row.pos,
            "team": team,
            "status": status.get(clean_name(row["name"]), ""),
        }
        player = _player(state, pid, info, by_team[team], models, date)
        if pid in learned:
            player["learned"] = learned[pid]
        players.append(player)
    known = {p["id"] for p in players}
    lines = [
        [p.pid, p.stat, p.target, p.over, p.under, p.book]
        for p in prices
        if p.pid in known
    ]
    return {
        "date": date,
        **notes,
        "stats": list(STATS),
        "resultStats": RESULT_STATS,
        "models": {k: asdict(v) for k, v in models.items()},
        "games": today,
        "players": players,
        "lines": lines,
        "skipped": len(prices) - len(lines),
        "results": _results(season.box, schedule, date),
    }


def expected_out(games: pd.DataFrame, injuries: list[dict]) -> set[int]:
    """Player ids listed as out or doubtful."""
    listed = {clean_name(r["name"]) for r in injuries if is_out(r["status"])}
    names = games.drop_duplicates("pid", keep="last")
    return {
        int(pid)
        for pid, name in zip(names.pid, names.name)
        if clean_name(name) in listed
    }


def absent(games: pd.DataFrame, out: set[int], teams: set[str]) -> list[dict]:
    """Who the projections leave out, so the page can spot late changes."""
    usual = games.groupby("pid").agg(
        name=("name", "last"), team=("team", "last"), minutes=("min", "mean")
    )
    missing = usual[usual.index.isin(out) & usual.team.isin(teams)]
    return missing.round({"minutes": 1}).to_dict("records")


def _results(
    box: pd.DataFrame, schedule: pd.DataFrame, date: str
) -> dict[str, dict]:
    """Recent final box scores, used to settle tracked bets."""
    start = f"{pd.Timestamp(date) - pd.Timedelta(days=RESULT_DAYS):%Y-%m-%d}"
    done = set(schedule[schedule.status_type_completed].game_id.astype(int))
    recent = box[(box.date >= start) & box.game_id.isin(done)]
    out: dict[str, dict] = {}
    for row in recent.to_dict("records"):
        out.setdefault(str(row["game_id"]), {})[str(row["pid"])] = [
            int(row[s]) for s in RESULT_STATS
        ]
    return out


def is_out(status: str) -> bool:
    """Treat out and doubtful players as missing."""
    return status.lower() in OUT_STATUSES


def save(board: dict, path: str) -> None:
    """Write the board compactly."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(board, handle, separators=(",", ":"), ensure_ascii=False)
