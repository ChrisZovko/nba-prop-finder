"""Shared helpers for the tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from propfinder import model
from propfinder.features import BASE_STATS, COMBOS
from propfinder.records import COUNTS

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "web" / "engine.js"
MODELS = model.load(str(ROOT / "models" / "params.json"))
TEAMS = {1: "AAA", 2: "BBB"}


def run_js(body: str, payload: object) -> object:
    """Run a snippet against the site's scoring engine."""
    script = (
        f"const E=require({json.dumps(str(ENGINE))});"
        "const d=JSON.parse(require('fs').readFileSync(0));"
        f"process.stdout.write(JSON.stringify((()=>{{{body}}})()))"
    )
    done = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)


def fake_season(days: int = 24) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two teams meeting every other day, with players sitting at random."""
    rng = np.random.default_rng(7)
    positions = ["PG", "SG", "SF", "PF", "C", "C", "SG", "SF"]
    rows, schedule = [], []
    for day in range(days):
        date = pd.Timestamp("2026-11-01") + pd.Timedelta(days=day * 2)
        schedule.append(
            {
                "game_id": day,
                "game_date": date.strftime("%Y-%m-%d"),
                "game_date_time": f"{date:%Y-%m-%d} 19:00:00-05:00",
                "home_abbreviation": "AAA",
                "away_abbreviation": "BBB",
                "status_type_completed": True,
            }
        )
        for side, team in enumerate(("AAA", "BBB")):
            for slot, pos in enumerate(positions):
                if rng.random() < 0.15:
                    continue
                row = {
                    "game_id": day,
                    "date": date,
                    "pid": side * 100 + slot + 1,
                    "name": f"{team} Player{'abcdefgh'[slot]}",
                    "pos": pos,
                    "team": team,
                    "opp": "BBB" if side == 0 else "AAA",
                    "home": 1 - side,
                    "min": float(rng.integers(14, 37)),
                    "fga": 8.0,
                }
                row |= {s: float(rng.poisson(5)) for s in BASE_STATS}
                row |= {c: sum(row[s] for s in p) for c, p in COMBOS.items()}
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(schedule)


def fake_counts(rng: np.random.Generator, minutes: float) -> dict:
    """One player's counts, with makes that add up to his points."""
    row = {c: float(rng.poisson(minutes / 12)) for c in COUNTS.values()}
    made, threes = rng.poisson(minutes / 5), rng.poisson(minutes / 18)
    threes, free = min(made, threes), rng.poisson(minutes / 14)
    misses = rng.poisson([minutes / 5, minutes / 14, minutes / 50])
    return row | {
        "field_goals_made": float(made),
        "three_point_field_goals_made": float(threes),
        "free_throws_made": float(free),
        "field_goals_attempted": float(made + misses[0]),
        "three_point_field_goals_attempted": float(threes + misses[1]),
        "free_throws_attempted": float(free + misses[2]),
        "points": float(2 * made + threes + free),
    }


def fake_box(days: int = 30, season: int = 2027) -> pd.DataFrame:
    """Raw box scores for two teams, in the public file's own columns."""
    rng, rows = np.random.default_rng(11), []
    start = pd.Timestamp(f"{season - 1}-11-01")
    for day in range(days):
        date = start + pd.Timedelta(days=2 * day)
        for team, name in TEAMS.items():
            for slot in range(9):
                sits = rng.random() < 0.12
                hurt = sits and rng.random() < 0.5
                minutes = 0.0 if sits else float(rng.integers(8, 38))
                rows.append(
                    {
                        "game_id": season * 1000 + day,
                        "season": season,
                        "season_type": 2,
                        "game_date": date.date(),
                        "game_date_time": date + pd.Timedelta(hours=19),
                        "athlete_id": team * 100 + slot,
                        "athlete_display_name": f"{name} {'abcdefghi'[slot]}",
                        "athlete_position_abbreviation": "GFC"[slot % 3],
                        "team_id": team,
                        "team_abbreviation": name,
                        "opponent_team_id": 3 - team,
                        "home_away": "home" if team == 1 else "away",
                        "minutes": minutes,
                        "reason": "LEFT KNEE" if hurt else "COACH'S DECISION",
                        "starter": slot < 5,
                        "plus_minus": "+3",
                        "rebounds": 0.0,
                        "team_score": 110 + team,
                        "opponent_team_score": 113 - team,
                        **fake_counts(rng, minutes),
                    }
                )
    return pd.DataFrame(rows)
