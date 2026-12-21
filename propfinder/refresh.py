"""Rebuild the website's data: python -m propfinder.refresh

Downloads this season's box scores, today's schedule, the injury list
and prop prices, then writes web/data.json. Each run also saves the
prices it saw, so past picks can be graded later.
"""

from __future__ import annotations

import argparse
import logging
import os
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from propfinder import board, boost, grade, model, odds, wide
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
DEFAULT_BOOKS = "fanduel,draftkings,betmgm,betrivers,espnbet,fanatics"
SEASON_START_MONTH = 10
LOG = logging.getLogger("propfinder")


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


def team_key(name: str) -> str:
    """Match team names across feeds, including the Clippers' two."""
    return odds.clean_name(name.replace("Los Angeles", "LA"))


def paid_prices(
    schedule: pd.DataFrame, games: list[dict], ids: dict[str, int], books: str
) -> list[odds.Price]:
    """Collect prices from The Odds API for today's games."""
    wanted = {game["id"] for game in games}
    today = schedule[schedule.game_id.astype(int).isin(wanted)]
    by_home = {
        team_key(row.home_display_name): int(row.game_id)
        for row in today.itertuples()
    }
    events, _ = odds.get_json(
        f"{odds.ODDS_API}/events?apiKey={os.environ['ODDS_API_KEY']}"
    )
    tips = {game["id"]: pd.Timestamp(game["tip"]) for game in games}
    prices: list[odds.Price] = []
    for event in events:
        game_id = by_home.get(team_key(event["home_team"]))
        if game_id is None:
            continue
        apart = abs(pd.Timestamp(event["commence_time"]) - tips[game_id])
        if apart > pd.Timedelta(hours=6):
            continue
        found, left = odds.fetch_odds_api(event["id"], game_id, ids, books)
        LOG.info("%d prices, %s credits left", len(found), left)
        prices += found
    return prices


def learned_projections(
    games: pd.DataFrame, today: list[dict], date: str, out: set[int]
) -> dict[int, dict[str, float]]:
    """Run the trained trees on tonight's players."""
    rows = wide.tonight_rows(games, today, date, out)
    if rows.empty:
        return {}
    trees = boost.load(ROOT / "models")
    means = {stat: boost.project(trees, rows, stat) for stat in STATS}
    return {
        int(pid): {stat: float(means[stat][i]) for stat in STATS}
        for i, pid in enumerate(rows.pid)
    }


def main() -> None:
    """Run one refresh."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--date", help="YYYY-MM-DD, default today (Eastern)")
    parser.add_argument("--books", default=DEFAULT_BOOKS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    now = datetime.now(EASTERN)
    date = args.date or now.strftime("%Y-%m-%d")
    year = season_for(datetime.strptime(date, "%Y-%m-%d"))
    box = download(
        f"{SOURCE}/player_box/parquet/player_box_{year}.parquet",
        ROOT / "data" / f"box_{year}.parquet",
    )
    plan = download(
        f"{SOURCE}/schedules/parquet/nba_schedule_{year}.parquet",
        ROOT / "data" / f"schedule_{year}.parquet",
    )
    games, schedule = load_games(str(box)), pd.read_parquet(plan)
    today = board.slate(schedule, date)
    if os.environ.get("ODDS_API_KEY"):
        ids = {
            odds.clean_name(name): int(pid)
            for pid, name in zip(games.pid, games.name)
        }
        prices, source = (
            paid_prices(schedule, today, ids, args.books),
            "Prices",
        )
    else:
        prices, source = espn_prices(today), "DraftKings prices"
    if today and not prices:
        raise SystemExit("No prices came back, so the old board was kept.")
    stamp = now.strftime("%A, %B %-d at %-I:%M %p ET")
    models = model.load(str(ROOT / "params.json"))
    models = grade.match_ladders(prices, models)
    injuries = fetch_injuries()
    out = board.expected_out(games, injuries)
    learned = learned_projections(games, today, date, out)
    archive = ROOT / "archive"
    grade.write_snapshot(
        archive, now, date, prices, grade.projections_from(learned)
    )
    graded = grade.update(archive, games, schedule, models)
    notes = {
        "oddsNote": f"{source} collected {stamp}.",
        "injuryNote": f"ESPN injury list, collected {stamp}.",
        "grading": grade.learn_trust(graded),
    }
    data = board.build(
        games,
        schedule,
        date,
        prices,
        injuries,
        models,
        notes,
        learned,
    )
    board.save(data, str(ROOT / "web" / "data.json"))
    LOG.info("%d games, %d lines", len(today), len(data["lines"]))


if __name__ == "__main__":
    main()
