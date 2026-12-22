"""The best-bets scan: every book, today and tomorrow, plus its record.

Ties together the price feeds, the market's shared number, the paper
record and the block of data the website reads.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path

import pandas as pd

from propfinder import feeds, market, paper
from propfinder.feeds import BOOKS, EXCHANGES, OFFSHORE, VENUES, Quote, Report
from propfinder.odds import Price, clean_name

LOG = logging.getLogger("propfinder")
AMERICAN_EVEN = 2.0
SIDES = ("under", "over")


@dataclass(frozen=True)
class Files:
    """Where the learned settings and the paper record live."""

    settings: Path
    archive: Path

    @property
    def log(self) -> Path:
        """The paper bets."""
        return self.archive / "paper.csv"


@dataclass(frozen=True)
class Slate:
    """Upcoming games, and what our model says about them."""

    games: list[dict]
    dates: dict[int, str]
    homes: dict[int, str]
    hints: dict[market.Key, market.Hint]


@dataclass(frozen=True)
class Season:
    """Box scores so far, and which games are over."""

    games: pd.DataFrame
    finished: set[int]

    def ids(self) -> dict[str, int]:
        """Player ids by simplified name."""
        return {
            clean_name(name): int(pid)
            for pid, name in zip(self.games.pid, self.games.name)
        }

    def names(self) -> dict[int, tuple[str, str]]:
        """Each player's name and latest team."""
        last = self.games.drop_duplicates("pid", keep="last")
        return {
            int(r.pid): (r.name_, r.team)
            for r in last.rename(columns={"name": "name_"}).itertuples()
        }

    def results(self) -> dict[tuple[int, int, str], float]:
        """Final numbers for finished games."""
        done = self.games[self.games.game_id.isin(self.finished)]
        return {
            (int(row["game_id"]), int(row["pid"]), stat): float(row[stat])
            for row in done.to_dict("records")
            for stat in market.CURVES
        }


def collect(
    slate: Slate, ids: dict[str, int], meter: feeds.Meter
) -> tuple[list[Quote], list[Report]]:
    """Ask every service that has a key for prices."""
    calls: list[tuple[str, Callable]] = [
        (
            "PROPLINE_KEY",
            lambda: feeds.fetch_propline(slate.games, slate.homes, ids),
        ),
        (
            "ODDS_API_KEY",
            lambda: feeds.fetch_odds_api(slate.games, slate.homes, ids, meter),
        ),
    ]
    replies = [call() for key, call in calls if os.environ.get(key)]
    for _, report in replies:
        LOG.info("%s", report)
    return feeds.merge(q for q, _ in replies), [r for _, r in replies]


def american(odds: float) -> int:
    """Turn total return per $1 into an American price."""
    if odds >= AMERICAN_EVEN:
        return round((odds - 1) * 100)
    return round(-100 / (odds - 1))


def board_prices(quotes: list[Quote], games: set[int]) -> list[Price]:
    """Give the main board every price a New Yorker can use."""
    return [
        Price(
            q.game_id,
            q.pid,
            q.stat,
            market.reach(q.line),
            american(q.over) if q.over else None,
            american(q.under) if q.under else None,
            VENUES[q.book],
        )
        for q in quotes
        if q.book in VENUES and q.game_id in games
    ]


def hours_away(games: list[dict], now: datetime) -> dict[int, float]:
    """Hours until each game tips off."""
    clock = pd.Timestamp(now)
    return {
        g["id"]: (pd.Timestamp(g["tip"]) - clock).total_seconds() / 3600
        for g in games
    }


def catch_up(files: Files, season: Season) -> pd.DataFrame:
    """Grade finished paper bets and learn from finished days."""
    settings = market.load(files.settings)
    results = season.results()
    log = paper.grade(
        paper.read_log(files.log),
        files.archive,
        results,
        season.finished,
        settings,
    )
    learned = False
    for path in sorted(files.archive.glob("market_*_late.json.gz")):
        date = path.name.split("_")[1]
        played = season.games[season.games.date.astype(str).str[:10] == date]
        if len(played) and set(played.game_id) <= season.finished:
            learned |= paper.learn(settings, files.archive, date, results)
    if learned:
        market.save(settings, files.settings)
    return log


def scan(
    slate: Slate, season: Season, files: Files, now: datetime
) -> tuple[dict, list[Quote]]:
    """Run the whole scan. Returns the site's data and the quotes."""
    log = catch_up(files, season)
    meter = feeds.Meter(files.archive / "odds_api.json", now)
    quotes, reports = collect(slate, season.ids(), meter)
    hours = hours_away(slate.games, now)
    found = market.read_market(
        quotes, slate.hints, hours, market.load(files.settings)
    )
    when = paper.Moment(now, slate.dates, hours)
    names = season.names()
    plain = {pid: name for pid, (name, _) in names.items()}
    for side, timing in product(SIDES, (market.in_time, market.night_before)):
        picks = market.best_picks(quotes, found, hours, side, timing)
        log = paper.add_picks(log, picks, plain, when)
    paper.save_scan(files.archive, found, when)
    log.to_csv(files.log, index=False)
    data = describe(quotes, found, slate, names)
    data["feeds"] = [vars(r) for r in reports]
    data["taken"] = now.isoformat(timespec="minutes")
    data["record"] = {s: paper.summary(log, s) for s in SIDES}
    data["recent"] = paper.recent(log, SIDES[0])
    return data, quotes


def describe(
    quotes: list[Quote],
    found: dict[market.Key, market.Middle],
    slate: Slate,
    names: dict[int, tuple[str, str]],
) -> dict:
    """Pack prices and shared numbers tightly for the site."""
    venues, order = list(VENUES), {k: i for i, k in enumerate(found)}
    low, high = market.ODDS_RANGE
    prices = []
    for q in quotes:
        key = (q.game_id, q.pid, q.stat)
        usable = any(o and low <= o <= high for o in (q.over, q.under))
        if key in order and q.book in VENUES and usable:
            prices.append(
                [
                    order[key],
                    venues.index(q.book),
                    q.line,
                    round(q.over, 4) if q.over else None,
                    round(q.under, 4) if q.under else None,
                ]
            )
    players = {m.pid for m in found.values()}
    return {
        "venues": [[k, VENUES[k], int(k in EXCHANGES)] for k in venues],
        "reference": [(BOOKS | OFFSHORE)[k] for k in market.REFERENCE],
        "curves": market.CURVES,
        "rules": {
            "odds": market.ODDS_RANGE,
            "value": market.MIN_VALUE,
            "others": market.FEWEST_OTHERS,
            "game": market.PER_GAME,
            "night": market.NIGHT_HOURS,
            "cutoff": [
                market.CUTOFF_HOURS["book"],
                market.CUTOFF_HOURS["exchange"],
            ],
        },
        "games": slate.games,
        "players": {str(p): list(names.get(p, ("", ""))) for p in players},
        "rows": [
            [
                m.game_id,
                m.pid,
                m.stat,
                round(m.mean, 3),
                round(m.median, 2),
                [market.REFERENCE.index(b) for b in m.books],
            ]
            for m in found.values()
        ],
        "prices": prices,
    }
