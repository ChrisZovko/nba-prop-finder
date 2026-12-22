"""Prices from many sportsbooks and exchanges at once.

Two services work, alone or together:
  * PropLine (PROPLINE_KEY), free for 1,000 requests a day
  * The Odds API (ODDS_API_KEY), which charges per market, so its
    credits are rationed to last the month
"""

from __future__ import annotations

import calendar
import json
import logging
import os
import urllib.error
import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from propfinder.odds import clean_name, get_json

PROPLINE = "https://api.prop-line.com/v1/sports/basketball_nba"
ODDS_API = "https://api.the-odds-api.com/v4/sports/basketball_nba"
MARKETS = {
    "player_points": "PTS",
    "player_rebounds": "REB",
    "player_assists": "AST",
    "player_threes": "FG3M",
    "player_points_rebounds_assists": "PRA",
}
BOOKS = {
    "fanduel": "FanDuel",
    "draftkings": "DraftKings",
    "betmgm": "BetMGM",
    "williamhill_us": "Caesars",
    "betrivers": "BetRivers",
    "fanatics": "Fanatics",
}
EXCHANGES = {"novig": "Novig", "prophetx": "ProphetX"}
OFFSHORE = {"betonlineag": "BetOnline", "bovada": "Bovada"}
VENUES = BOOKS | EXCHANGES
WANTED = tuple(VENUES | OFFSHORE)
ALIASES = {"caesars": "williamhill_us", "betonline": "betonlineag"}
SIDES = {"over": "over", "yes": "over", "under": "under", "no": "under"}
WINNINGS_CUT = {"prophetx": 0.02}
SAME_GAME = pd.Timedelta(hours=6)
CREDITS_PER_GAME = len(MARKETS)
SPARE_CREDITS = 10
SMALLEST_PRICE = 100
FEED_TROUBLE = (urllib.error.URLError, TimeoutError, ValueError)
ODD_SHAPE = (KeyError, TypeError, AttributeError)
LOG = logging.getLogger("propfinder")


@dataclass(frozen=True)
class Quote:
    """One book's prices on one line, as decimal odds after any fee."""

    game_id: int
    pid: int
    stat: str
    line: float
    book: str
    over: float | None
    under: float | None


@dataclass
class Report:
    """What one service sent back, shown on the site."""

    name: str
    games: int = 0
    prices: int = 0
    books: list[str] = field(default_factory=list)
    left: str = ""
    error: str = ""


def decimal(american: float) -> float:
    """Turn an American price into total return per $1."""
    if american > 0:
        return 1 + american / 100
    return 1 + 100 / -american


def after_fee(book: str, outcome: dict) -> float:
    """Return per $1 once the venue has taken its cut of a win."""
    paid = outcome.get("price_after_fees")
    if paid is not None:
        return decimal(float(paid))
    gross = decimal(float(outcome["price"]))
    return 1 + (gross - 1) * (1 - WINNINGS_CUT.get(book, 0.0))


def parse_event(event: dict, game_id: int, ids: dict[str, int]) -> list[Quote]:
    """Turn one game's reply into quotes. Both services share a shape."""
    quotes: list[Quote] = []
    for block in event.get("bookmakers", []):
        book = ALIASES.get(block.get("key", ""), block.get("key", ""))
        if book not in WANTED:
            continue
        sides: dict[tuple, dict[str, float]] = {}
        for market in block.get("markets", []):
            _read_market(market, book, ids, sides)
        quotes += [
            Quote(game_id, *key, book, two.get("over"), two.get("under"))
            for key, two in sides.items()
        ]
    return quotes


def _read_market(
    market: dict, book: str, ids: dict[str, int], sides: dict
) -> None:
    """Add one market's outcomes to `sides`, keeping the best price."""
    stat = MARKETS.get(market.get("key", "").removesuffix("_alternate"))
    if stat is None or market.get("suspended_at"):
        return
    for outcome in market.get("outcomes", []):
        pid = ids.get(clean_name(outcome.get("description") or ""))
        side = SIDES.get(str(outcome.get("name", "")).lower())
        line = _line(outcome, market.get("line_type"))
        if None in (pid, side, line) or not _real(outcome.get("price")):
            continue
        seen = sides.setdefault((pid, stat, line), {})
        seen[side] = max(seen.get(side, 0.0), after_fee(book, outcome))


def _real(price: object) -> bool:
    """American prices are never closer to zero than 100."""
    return price is not None and abs(float(str(price))) >= SMALLEST_PRICE


def _line(outcome: dict, market_type: str | None) -> float | None:
    """Read a half-point line. "25 or more" is the same as over 24.5."""
    point = outcome.get("point")
    if point is None:
        return None
    line = float(point)
    if line % 1 == 0.5:
        return line
    kind = outcome.get("line_type") or market_type
    return line - 0.5 if kind == "milestone" else None


def team_key(name: str) -> str:
    """Match team names across feeds, including the Clippers' two."""
    return clean_name(name.replace("Los Angeles", "LA"))


def match_events(
    events: Iterable[dict], games: list[dict], homes: dict[int, str]
) -> list[tuple[str, int]]:
    """Pair a service's own game ids with ours."""
    by_home: dict[str, list[dict]] = {}
    for game in games:
        by_home.setdefault(team_key(homes[game["id"]]), []).append(game)
    pairs = []
    for event in events:
        start = pd.Timestamp(event["commence_time"])
        for game in by_home.get(team_key(event["home_team"]), []):
            if abs(start - pd.Timestamp(game["tip"])) <= SAME_GAME:
                pairs.append((str(event["id"]), game["id"]))
    return pairs


def daily_games(left: float, now: datetime, used: int = 0) -> int:
    """How many more games today's share of the credits covers.

    `used` is how many games were already paid for today, so running
    every half hour does not spend the month in one afternoon.
    """
    days = calendar.monthrange(now.year, now.month)[1] - now.day + 1
    start = left + used * CREDITS_PER_GAME - SPARE_CREDITS
    return max(0, int(start / days / CREDITS_PER_GAME) - used)


@dataclass
class Meter:
    """Remembers how many paid games were fetched today."""

    path: Path
    now: datetime

    @property
    def used(self) -> int:
        """Games paid for so far today."""
        if not self.path.exists():
            return 0
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        return int(saved["games"]) if saved["day"] == self.day else 0

    @property
    def day(self) -> str:
        """Today's date."""
        return f"{self.now:%Y-%m-%d}"

    def add(self, games: int) -> None:
        """Record games that were just paid for."""
        body = {"day": self.day, "games": self.used + games}
        self.path.write_text(json.dumps(body), encoding="utf-8")


def _collect(
    name: str,
    base: str,
    query: dict[str, str],
    secret: dict[str, str],
    pairs: list[tuple[str, int]],
    ids: dict[str, int],
) -> tuple[list[Quote], Report]:
    """Download each game, keeping what arrived if one of them fails."""
    report, quotes = Report(name), []
    text = urllib.parse.urlencode(query)
    for event_id, game_id in pairs:
        url = f"{base}/events/{event_id}/odds?{text}"
        try:
            event, headers = get_json(url, secret)
            found = parse_event(event, game_id, ids)
        except (*FEED_TROUBLE, *ODD_SHAPE) as error:
            report.error = _plain(error)
            continue
        quotes += found
        report.games += bool(found)
        report.left = _left(headers) or report.left
    report.prices = len(quotes)
    names = VENUES | OFFSHORE
    report.books = sorted({names[q.book] for q in quotes})
    return quotes, report


def _plain(error: Exception) -> str:
    """Describe a failure without ever printing the address or key."""
    code = getattr(error, "code", None)
    return f"error {code}" if code else type(error).__name__


def _left(headers: dict[str, str]) -> str:
    """Requests or credits left, whichever name the service uses."""
    lower = {k.lower(): v for k, v in headers.items()}
    return lower.get("x-daily-remaining") or lower.get(
        "x-requests-remaining", ""
    )


def fetch_propline(
    games: list[dict], homes: dict[int, str], ids: dict[str, int]
) -> tuple[list[Quote], Report]:
    """Collect every wanted price from PropLine."""
    secret = {"X-API-Key": os.environ["PROPLINE_KEY"].strip()}
    try:
        events, _ = get_json(f"{PROPLINE}/events", secret)
        pairs = match_events(events, games, homes)
    except (*FEED_TROUBLE, *ODD_SHAPE) as error:
        return [], Report("PropLine", error=_plain(error))
    query = {"markets": ",".join(MARKETS), "includeFees": "true"}
    return _collect("PropLine", PROPLINE, query, secret, pairs, ids)


def fetch_odds_api(
    games: list[dict],
    homes: dict[int, str],
    ids: dict[str, int],
    meter: Meter,
) -> tuple[list[Quote], Report]:
    """Collect main lines from The Odds API within today's ration."""
    key = {"apiKey": os.environ["ODDS_API_KEY"].strip()}
    try:
        events, headers = get_json(
            f"{ODDS_API}/events?{urllib.parse.urlencode(key)}"
        )
        matched = match_events(events, games, homes)
    except (*FEED_TROUBLE, *ODD_SHAPE) as error:
        return [], Report("The Odds API", error=_plain(error))
    query = key | {
        "markets": ",".join(MARKETS),
        "bookmakers": ",".join(WANTED),
        "oddsFormat": "american",
    }
    left = float(_left(headers) or 0)
    allowed = daily_games(left, meter.now, meter.used)
    pairs = matched[:allowed]
    if pairs:
        meter.add(len(pairs))
    return _collect("The Odds API", ODDS_API, query, {}, pairs, ids)


def merge(groups: Iterable[list[Quote]]) -> list[Quote]:
    """Combine services. The first one to quote a line wins."""
    seen: dict[tuple, Quote] = {}
    for quotes in groups:
        for q in quotes:
            seen.setdefault((q.game_id, q.pid, q.stat, q.line, q.book), q)
    return list(seen.values())


def switched_on() -> bool:
    """Whether any multi-book service has a key."""
    return any(os.environ.get(k) for k in ("PROPLINE_KEY", "ODDS_API_KEY"))
