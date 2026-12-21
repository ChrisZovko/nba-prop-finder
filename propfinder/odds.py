"""Collect prop prices from free and paid feeds into one simple shape.

Two sources are supported:
  * ESPN's public feed (DraftKings prices, no key needed)
  * The Odds API (many books, needs ODDS_API_KEY in the environment)
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

ESPN = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
ESPN_BOOK_ID = 100
ODDS_API = "https://api.the-odds-api.com/v4/sports/basketball_nba"
TIMEOUT_SECONDS = 30
PAIR_TOTAL_RANGE = (1.0, 1.2)
SKIP_WORDS = ("half", "quarter", "1st", "2nd", "3rd", "4th", "first")
WORD_TO_STAT = {
    "point": "PTS",
    "rebound": "REB",
    "assist": "AST",
    "steal": "STL",
    "block": "BLK",
    "turnover": "TOV",
}
GROUPS = {
    frozenset({"PTS", "REB", "AST"}): "PRA",
    frozenset({"PTS", "REB"}): "PR",
    frozenset({"PTS", "AST"}): "PA",
    frozenset({"REB", "AST"}): "RA",
    frozenset({"STL", "BLK"}): "STOCKS",
}
ODDS_API_MARKETS = {
    "player_points": "PTS",
    "player_rebounds": "REB",
    "player_assists": "AST",
    "player_threes": "FG3M",
    "player_steals": "STL",
    "player_blocks": "BLK",
    "player_turnovers": "TOV",
    "player_points_rebounds_assists": "PRA",
    "player_points_rebounds": "PR",
    "player_points_assists": "PA",
    "player_rebounds_assists": "RA",
    "player_blocks_steals": "STOCKS",
}


@dataclass(frozen=True)
class Price:
    """One line: reach `target` or more, or finish under it."""

    game_id: int
    pid: int
    stat: str
    target: int
    over: int | None
    under: int | None
    book: str


def implied(american: int) -> float:
    """Return the win rate a price needs to break even."""
    if american > 0:
        return 100 / (american + 100)
    return -american / (-american + 100)


def stat_from_name(name: str) -> str | None:
    """Translate a feed's market name into one of our stat codes."""
    text = name.lower()
    if any(word in text for word in SKIP_WORDS):
        return None
    if "3-point" in text or "three" in text:
        return "FG3M"
    found = [code for word, code in WORD_TO_STAT.items() if word in text]
    if len(found) == 1:
        return found[0]
    return GROUPS.get(frozenset(found))


def get_json(url: str) -> tuple[Any, dict[str, str]]:
    """Download JSON and return it with the response headers."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as reply:
        return json.load(reply), dict(reply.headers)


def parse_espn(items: Iterable[dict], game_id: int) -> list[Price]:
    """Turn ESPN prop items into prices.

    Main lines arrive as two consecutive items, over first and then
    under. "Milestones" are single prices for reaching a number.
    """
    prices: list[Price] = []
    waiting: tuple = ()
    for item in items:
        name = item.get("type", {}).get("name", "")
        stat = stat_from_name(name)
        match = re.search(
            r"athletes/(\d+)", item.get("athlete", {}).get("$ref", "")
        )
        value = item.get("current", {}).get("target", {}).get("value")
        american = _espn_price(item)
        if not (stat and match and value is not None and american):
            waiting = ()
            continue
        pid, value = int(match.group(1)), float(value)
        if "milestone" in name.lower():
            prices.append(
                Price(
                    game_id,
                    pid,
                    stat,
                    int(value),
                    american,
                    None,
                    "DraftKings",
                )
            )
            continue
        key = (pid, stat, value)
        if waiting and waiting[0] == key:
            total = implied(waiting[1]) + implied(american)
            if PAIR_TOTAL_RANGE[0] <= total <= PAIR_TOTAL_RANGE[1]:
                prices.append(
                    Price(
                        game_id,
                        pid,
                        stat,
                        int(value + 0.5),
                        waiting[1],
                        american,
                        "DraftKings",
                    )
                )
            waiting = ()
        else:
            waiting = (key, american)
    return prices


def _espn_price(item: dict) -> int | None:
    """Read an American price from an ESPN item."""
    text = str(item.get("odds", {}).get("american", {}).get("value", ""))
    if text.upper() == "EVEN":
        return 100
    try:
        return int(float(text.replace("+", "")))
    except ValueError:
        return None


def fetch_espn(game_id: int) -> list[Price]:
    """Download every prop page for one game."""
    base = (
        f"{ESPN}/events/{game_id}/competitions/{game_id}"
        f"/odds/{ESPN_BOOK_ID}/propBets?limit=1000"
    )
    first, _ = get_json(f"{base}&page=1")
    items = list(first.get("items", []))
    for page in range(2, int(first.get("pageCount", 1)) + 1):
        items += get_json(f"{base}&page={page}")[0].get("items", [])
    return parse_espn(items, game_id)


def clean_name(name: str) -> str:
    """Simplify a name so feeds that spell it differently still match."""
    plain = unicodedata.normalize("NFKD", name)
    plain = "".join(c for c in plain if not unicodedata.combining(c)).lower()
    plain = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", plain)
    return re.sub(r"[^a-z]", "", plain)


def parse_odds_api(
    event: dict, game_id: int, ids: dict[str, int]
) -> list[Price]:
    """Turn one Odds API event into prices, keeping every book."""
    prices: list[Price] = []
    for book in event.get("bookmakers", []):
        sides: dict[tuple, dict[str, int]] = {}
        for market in book.get("markets", []):
            stat = ODDS_API_MARKETS.get(
                market["key"].removesuffix("_alternate")
            )
            for outcome in market.get("outcomes", []):
                pid = ids.get(clean_name(outcome.get("description", "")))
                point = outcome.get("point")
                if stat is None or pid is None or point is None:
                    continue
                key = (pid, stat, int(float(point) + 0.5))
                sides.setdefault(key, {})[outcome["name"]] = int(
                    outcome["price"]
                )
        prices += [
            Price(
                game_id,
                *key,
                side.get("Over"),
                side.get("Under"),
                book["title"],
            )
            for key, side in sides.items()
        ]
    return prices


def fetch_odds_api(
    event_id: str, game_id: int, ids: dict[str, int], books: str
) -> tuple[list[Price], str]:
    """Download one event's props. Returns prices and credits left."""
    markets = list(ODDS_API_MARKETS)
    markets += [
        f"{m}_alternate" for m in markets if m != "player_blocks_steals"
    ]
    query = urllib.parse.urlencode(
        {
            "apiKey": os.environ["ODDS_API_KEY"],
            "markets": ",".join(markets),
            "bookmakers": books,
            "oddsFormat": "american",
        }
    )
    event, headers = get_json(f"{ODDS_API}/events/{event_id}/odds?{query}")
    left = headers.get("x-requests-remaining", "unknown")
    return parse_odds_api(event, game_id, ids), left


def save(prices: list[Price], path: str) -> None:
    """Write prices to JSON."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump([asdict(p) for p in prices], handle)


def load(path: str) -> list[Price]:
    """Read prices from JSON."""
    with open(path, encoding="utf-8") as handle:
        return [Price(**row) for row in json.load(handle)]
