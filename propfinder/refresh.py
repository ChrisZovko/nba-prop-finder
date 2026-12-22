"""Rebuild the website's data: python -m propfinder.refresh

Downloads this season's box scores, the schedule, the injury list and
every price it can reach, projects each player, then writes
web/data.json. Prices and picks are saved so they can be graded later.
"""

from __future__ import annotations

import argparse
import logging
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from propfinder import (
    board,
    games as scores,
    history,
    ladders,
    memory,
    model,
    odds,
    outlook,
    projector,
    tonight,
    value,
)
from propfinder.features import STATS, load_games

ROOT = Path(__file__).resolve().parent.parent
SOURCE = (
    "https://raw.githubusercontent.com/sportsdataverse/"
    "hoopR-nba-data/main/nba"
)
INJURIES = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
)
EASTERN = ZoneInfo("America/New_York")
SEASON_START_MONTH = 10
EVENING_HOUR = 17
LOG = logging.getLogger("propfinder")

Days = list[tuple[str, list[dict]]]


@dataclass(frozen=True)
class Season:
    """This season so far, in the shapes different steps need."""

    games: pd.DataFrame
    rows: pd.DataFrame
    schedule: pd.DataFrame


def season_for(day: datetime) -> int:
    """Return the year a season ends in, which is how files are named."""
    return day.year + (day.month >= SEASON_START_MONTH)


def download(url: str, path: Path) -> Path:
    """Save a file, replacing any older copy only once it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as reply:
        partial.write_bytes(reply.read())
    partial.replace(path)
    return path


def get_season(date: str) -> Season:
    """Download this season's box scores and schedule."""
    year = season_for(datetime.strptime(date, "%Y-%m-%d"))
    box = download(
        f"{SOURCE}/player_box/parquet/player_box_{year}.parquet",
        ROOT / "data" / f"box_{year}.parquet",
    )
    plan = download(
        f"{SOURCE}/schedules/parquet/nba_schedule_{year}.parquet",
        ROOT / "data" / f"schedule_{year}.parquet",
    )
    return Season(
        load_games(str(box)), history.read_season(box), pd.read_parquet(plan)
    )


def fetch_injuries() -> list[dict]:
    """Read ESPN's injury list."""
    payload, _ = odds.get_json(INJURIES)
    return [
        {"name": row["athlete"]["displayName"], "status": row["status"]}
        for team in payload["injuries"]
        for row in team["injuries"]
    ]


def espn_prices(games: list[dict]) -> list[odds.Price]:
    """Collect ESPN prices, skipping any game whose feed fails."""
    prices: list[odds.Price] = []
    for game in games:
        try:
            prices += odds.fetch_espn(game["id"])
        except (urllib.error.URLError, TimeoutError, KeyError) as error:
            LOG.warning(
                "No ESPN prices for %s at %s: %s",
                game["away"],
                game["home"],
                error,
            )
    return prices


def upcoming(schedule: pd.DataFrame, date: str, now: datetime) -> Days:
    """Games still to start today, plus tomorrow's from the evening on.

    Books rarely post the next day's props before then.
    """
    clock = pd.Timestamp(now)
    tomorrow = f"{pd.Timestamp(date) + pd.Timedelta(days=1):%Y-%m-%d}"
    today = board.slate(schedule, date)
    ahead = [g for g in today if pd.Timestamp(g["tip"]) > clock]
    later = board.slate(schedule, tomorrow)
    return [
        (date, ahead),
        (tomorrow, later if now.hour >= EVENING_HOUR else []),
    ]


def project_days(
    season: Season, dates: list[str], today: str, out: set[int]
) -> tuple[dict[value.Player, dict[str, float]], dict[int, scores.Call]]:
    """Project every player and every score on the dates given."""
    folder = ROOT / "models"
    store = memory.load_memory(folder / "memory.npz")
    caller = scores.load(folder / "games.npz")
    tonight.replay(store, caller.ratings, season.rows, today)
    models = projector.load(folder)
    means: dict[value.Player, dict[str, float]] = {}
    calls: dict[int, scores.Call] = {}
    for date in dates:
        fixtures = tonight.fixtures(season.schedule, date)
        lines = {g.game_id: tonight.fetch_line(g.game_id) for g in fixtures}
        known = sum(not math.isnan(spread) for spread, _ in lines.values())
        LOG.info(
            "%s: betting lines for %d of %d games", date, known, len(lines)
        )
        pairs = tonight.matchups(store, fixtures, out)
        means |= tonight.project(models, tonight.describe(store, pairs, lines))
        for pair in pairs:
            game = pair.fixture.game_id
            calls[game] = caller.call(
                store,
                pair.game,
                pair.spots,
                lines[game],
                pair.fixture.neutral,
            )
    return means, calls


def make_slate(
    schedule: pd.DataFrame,
    days: Days,
    means: dict[value.Player, dict[str, float]],
) -> value.Slate:
    """Gather what the value scan needs to know about the games."""
    homes = dict(zip(schedule.game_id.astype(int), schedule.home_display_name))
    games = [game for _, found in days for game in found]
    later = [] if days[1][1] else board.slate(schedule, days[1][0])
    return value.Slate(
        games,
        {game["id"]: day for day, found in days for game in found},
        {game["id"]: homes[game["id"]] for game in games},
        means,
        later,
    )


def learned_table(
    means: dict[value.Player, dict[str, float]],
    games: set[int],
    rules: value.Rules,
) -> dict[int, dict[str, list[float]]]:
    """Projection and spread by player and stat, for the main board."""
    scatter = rules.evidence.scatter
    return {
        pid: {
            stat: [
                round(mine[stat], 3),
                (
                    round(
                        rules.evidence.spread(stat, mine[stat], mine["MIN"]), 3
                    )
                    if stat in scatter
                    else 0
                ),
            ]
            for stat in STATS
        }
        for (game, pid), mine in means.items()
        if game in games
    }


def build_board(
    season: Season,
    date: str,
    now: datetime,
    injuries: list[dict],
    scanned: tuple[dict, value.Prices, dict[value.Player, dict[str, float]]],
    espn: list[odds.Price],
) -> dict:
    """Assemble the file the website reads."""
    today = board.slate(season.schedule, date)
    blocks, prices, means = scanned
    ids = {game["id"] for game in today}
    lines = value.board_prices(espn, prices.quotes, ids)
    if today and not lines and not blocks["pickem"]["offers"]:
        LOG.warning("No prices came back.")
    rules = value.load_rules(ROOT / "rules.json")
    stamp = now.strftime("%A, %B %-d at %-I:%M %p ET")
    notes = {
        "oddsNote": f"Prices collected {stamp}.",
        "injuryNote": f"ESPN injury list, collected {stamp}.",
        "weights": rules.books.named(),
        **blocks,
    }
    models = ladders.match_ladders(
        espn, model.load(str(ROOT / "models" / "params.json"))
    )
    return board.build(
        board.Season(season.games, season.schedule, history.tidy(season.rows)),
        date,
        lines,
        injuries,
        models,
        notes,
        learned_table(means, ids, rules),
    )


def main() -> None:
    """Run one refresh."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--date", help="YYYY-MM-DD, default today (Eastern)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    now = datetime.now(EASTERN)
    date = args.date or now.strftime("%Y-%m-%d")
    season = get_season(date)
    injuries = fetch_injuries()
    out = board.expected_out(season.games, injuries)
    days = upcoming(season.schedule, date, now)
    today = board.slate(season.schedule, date)
    wanted = [day for day, _ in days]
    means, calls = project_days(season, wanted, date, out)
    espn = espn_prices(today)
    finished = season.schedule[season.schedule.status_type_completed]
    record = value.Season(
        history.tidy(season.rows), set(finished.game_id.astype(int))
    )
    scanned = value.scan(
        make_slate(season.schedule, days, means), record, espn, ROOT, now
    )
    data = build_board(season, date, now, injuries, scanned, espn)
    slips = data["pickem"]
    teams = {g[side] for g in slips["games"] for side in ("home", "away")}
    slips["absent"] = board.absent(season.games, out, teams)
    slips["news"] = INJURIES
    called = [g for day in wanted for g in board.slate(season.schedule, day)]
    data["outlook"] = outlook.pack(called, calls, scanned[2], record.names())
    board.save(data, str(ROOT / "web" / "data.json"))
    LOG.info(
        "%d games, %d lines, %d PrizePicks picks",
        len(today),
        len(data["lines"]),
        data["pickem"]["picks"],
    )


if __name__ == "__main__":
    main()
