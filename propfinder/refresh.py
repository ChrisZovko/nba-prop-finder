"""Rebuild the website's data: python -m propfinder.refresh

Downloads this season's box scores, today's schedule, the injury list
and prop prices, then writes web/data.json. Each run also saves the
prices it saw, so past picks can be graded later.
"""

from __future__ import annotations

import argparse
import logging
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import pandas as pd

from propfinder import (
    board,
    boost,
    feeds,
    grade,
    market,
    model,
    odds,
    value,
    wide,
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


def project_slate(
    games: pd.DataFrame,
    slate: list[dict],
    date: str,
    out: set[int],
    trees: dict[str, lgb.Booster],
) -> pd.DataFrame:
    """Run the trained trees on one day's players, one row each."""
    rows = wide.tonight_rows(games, slate, date, out)
    if rows.empty:
        return rows
    means = {f"p_{s}": boost.project(trees, rows, s) for s in STATS}
    keep = ["game_id", "pid", *(f"{s}_opp" for s in market.CURVES)]
    return rows[keep].assign(**means)


def learned_table(rows: pd.DataFrame) -> dict[int, dict[str, float]]:
    """Projections by player, for the main board."""
    return {
        int(row["pid"]): {s: float(row[f"p_{s}"]) for s in STATS}
        for row in rows.to_dict("records")
    }


def hints_from(frames: list[pd.DataFrame]) -> dict[market.Key, market.Hint]:
    """Projections and opponent strength, for the best-bets scan."""
    return {
        (int(row["game_id"]), int(row["pid"]), stat): market.Hint(
            float(row[f"p_{stat}"]), float(row[f"{stat}_opp"])
        )
        for frame in frames
        for row in frame.to_dict("records")
        for stat in market.CURVES
    }


def upcoming(
    schedule: pd.DataFrame, date: str, now: datetime
) -> list[tuple[str, list[dict]]]:
    """Games still to start today, plus tomorrow's from the evening on.

    Books rarely post the next day's props before then.
    """
    clock = pd.Timestamp(now)
    tomorrow = f"{pd.Timestamp(date) + pd.Timedelta(days=1):%Y-%m-%d}"
    later = board.slate(schedule, tomorrow)
    return [
        (date, [g for g in board.slate(schedule, date) if _ahead(g, clock)]),
        (tomorrow, later if now.hour >= EVENING_HOUR else []),
    ]


def _ahead(game: dict, clock: pd.Timestamp) -> bool:
    """Whether a game has yet to tip off."""
    return pd.Timestamp(game["tip"]) > clock


def make_slate(
    schedule: pd.DataFrame,
    days: list[tuple[str, list[dict]]],
    frames: list[pd.DataFrame],
) -> value.Slate:
    """Gather what the best-bets scan needs to know about the games."""
    homes = dict(zip(schedule.game_id.astype(int), schedule.home_display_name))
    games = [game for _, found in days for game in found]
    return value.Slate(
        games,
        {game["id"]: day for day, found in days for game in found},
        {game["id"]: homes[game["id"]] for game in games},
        hints_from(frames),
    )


def main() -> None:
    """Run one refresh."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--date", help="YYYY-MM-DD, default today (Eastern)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    now = datetime.now(EASTERN)
    date = args.date or now.strftime("%Y-%m-%d")
    games, schedule = get_season(date)
    injuries = fetch_injuries()
    out = board.expected_out(games, injuries)
    trees = boost.load(ROOT / "models")
    today = board.slate(schedule, date)
    learned = project_slate(games, today, date, out, trees)
    prices = espn_prices(today)
    extra = best_bets(games, schedule, date, now, out, trees, learned)
    data = build_board(
        games, schedule, date, now, injuries, prices, learned, extra
    )
    board.save(data, str(ROOT / "web" / "data.json"))
    LOG.info("%d games, %d lines", len(today), len(data["lines"]))


def get_season(date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    return load_games(str(box)), pd.read_parquet(plan)


def best_bets(
    games: pd.DataFrame,
    schedule: pd.DataFrame,
    date: str,
    now: datetime,
    out: set[int],
    trees: dict[str, lgb.Booster],
    learned: pd.DataFrame,
) -> tuple[dict, list[feeds.Quote]] | None:
    """Scan every book, if a price service is switched on."""
    if not feeds.switched_on():
        return None
    days = upcoming(schedule, date, now)
    tomorrow, later = days[1]
    frames = [learned, project_slate(games, later, tomorrow, out, trees)]
    finished = schedule[schedule.status_type_completed].game_id.astype(int)
    return value.scan(
        make_slate(schedule, days, frames),
        value.Season(games, set(finished)),
        value.Files(ROOT / "market.json", ROOT / "archive"),
        now,
    )


def build_board(
    games: pd.DataFrame,
    schedule: pd.DataFrame,
    date: str,
    now: datetime,
    injuries: list[dict],
    prices: list[odds.Price],
    learned: pd.DataFrame,
    extra: tuple[dict, list[feeds.Quote]] | None,
) -> dict:
    """Grade the past, then assemble the file the website reads."""
    today = board.slate(schedule, date)
    models = model.load(str(ROOT / "params.json"))
    models = grade.match_ladders(prices, models)
    table = learned_table(learned)
    archive = ROOT / "archive"
    grade.write_snapshot(
        archive,
        now,
        date,
        prices,
        grade.projections_from(table),
        {game["id"]: game["tip"] for game in today},
    )
    graded = grade.update(archive, games, schedule, models)
    stamp = now.strftime("%A, %B %-d at %-I:%M %p ET")
    source, everything = "DraftKings prices", list(prices)
    if extra:
        source = "Prices"
        ids = {game["id"] for game in today}
        everything += value.board_prices(extra[1], ids)
    if today and not everything:
        raise SystemExit("No prices came back, so the old board was kept.")
    notes = {
        "oddsNote": f"{source} collected {stamp}.",
        "injuryNote": f"ESPN injury list, collected {stamp}.",
        "grading": grade.learn_trust(graded),
        "market": extra[0] if extra else None,
    }
    return board.build(
        games, schedule, date, everything, injuries, models, notes, table
    )


if __name__ == "__main__":
    main()
