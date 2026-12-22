"""Find prices that are out of step with the rest of the market.

1. Read each book's expected number from its line and its price.
2. Take the middle of the books, then move it the way closing numbers
   tend to move: toward the sharper books and our own projection.
3. Allow for overs costing a little more than they should.
4. Compare the chance that leaves with every price on offer.

The settings were learned on 180,000 real prices and are kept in
market.json. New days are added to it as they finish.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from propfinder.feeds import BOOKS, EXCHANGES, OFFSHORE, VENUES, Quote
from propfinder.model import tail

CURVES = {"PTS": 3.0, "REB": 1.27, "AST": 1.16, "FG3M": 1.07, "PRA": 2.5}
GRID = np.concatenate(
    [
        np.arange(0.05, 3, 0.01),
        np.arange(3, 12, 0.02),
        np.arange(12, 70, 0.05),
    ]
)
REFERENCE = tuple(BOOKS | OFFSHORE)
INPUTS = (
    *REFERENCE,
    *EXCHANGES,
    "lean",
    "lean_night",
    "sum_PRA",
    "sum_PTS",
    "sum_REB",
    "opp",
)
BALANCED = (0.25, 0.75)
BOOK_CUT = (-0.02, 0.20)
FULL_LINE_SHARE = 0.9944
LIMITS = {"book": 0.3, "lean": 0.35, "sum": 0.1, "opp": 0.3, "move": 0.15}
NIGHT_HOURS = 14.0
CURVE_PEAK = 0.4
MIN_MEAN = 0.05
FEWEST_OTHERS = 3
ODDS_RANGE = (1.4, 3.5)
MIN_VALUE = 0.03
PER_GAME = 3
CUTOFF_HOURS = {"book": 5.0, "exchange": 2.0}

Key = tuple[int, int, str]


@dataclass(frozen=True)
class Hint:
    """What our own model says about one player and stat."""

    projection: float
    opponent: float


@dataclass(frozen=True)
class Middle:
    """Where the whole market puts one player's stat."""

    game_id: int
    pid: int
    stat: str
    median: float
    mean: float
    books: tuple[str, ...]
    inputs: tuple[float, ...]


@dataclass(frozen=True)
class Pick:
    """One price that looks better than the rest of the market."""

    quote: Quote
    side: str
    odds: float
    chance: float
    value: float


@dataclass
class Settings:
    """Everything learned so far, stored as running totals."""

    left: np.ndarray
    right: np.ndarray
    tax: dict[str, list[float]]
    days: list[str]

    def weights(self) -> np.ndarray:
        """Solve for how much each input moves the middle."""
        return np.linalg.solve(self.left, self.right)

    def over_tax(self, stat: str) -> float:
        """How far results fall short of the books, in curve units."""
        total, count = self.tax[stat]
        return total / count / CURVE_PEAK


def load(path: Path) -> Settings:
    """Read the running totals."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if tuple(raw["inputs"]) != INPUTS:
        raise ValueError("market.json was made for different inputs")
    return Settings(
        np.array(raw["left"]),
        np.array(raw["right"]),
        raw["tax"],
        raw["days"],
    )


def save(settings: Settings, path: Path) -> None:
    """Write the running totals."""
    body = {
        "inputs": INPUTS,
        "left": settings.left.round(5).tolist(),
        "right": settings.right.round(5).tolist(),
        "tax": settings.tax,
        "days": settings.days,
    }
    path.write_text(json.dumps(body), encoding="utf-8")


@lru_cache(maxsize=None)
def _curve(stat: str, target: int) -> np.ndarray:
    """Chance of reaching a target across the grid of expected values."""
    return tail(GRID, CURVES[stat], target)


def reach(line: float) -> int:
    """The number a player needs to beat a half-point line."""
    return int(np.floor(line)) + 1


def chance_over(stat: str, mean: float, line: float) -> float:
    """Chance of beating a line, given an expected value."""
    return float(np.interp(mean, GRID, _curve(stat, reach(line))))


def book_numbers(quotes: Iterable[Quote]) -> dict[Key, dict[str, float]]:
    """Each book's expected value, read from its most balanced line."""
    best: dict[tuple, tuple[float, float]] = {}
    for q in quotes:
        if not q.over or not q.under:
            continue
        over, under = 1 / q.over, 1 / q.under
        fair = over / (over + under)
        cut = over + under - 1
        if not BOOK_CUT[0] <= cut <= BOOK_CUT[1]:
            continue
        if not BALANCED[0] <= fair <= BALANCED[1]:
            continue
        key = (q.game_id, q.pid, q.stat, q.book)
        off = abs(fair - 0.5)
        if key not in best or off < best[key][0]:
            curve = _curve(q.stat, reach(q.line))
            best[key] = (off, float(np.interp(fair, curve, GRID)))
    out: dict[Key, dict[str, float]] = {}
    for (game, pid, stat, book), (_, mean) in best.items():
        out.setdefault((game, pid, stat), {})[book] = mean
    return out


def medians(numbers: dict[Key, dict[str, float]]) -> dict[Key, float]:
    """The middle sportsbook, for anything two or more of them price."""
    out = {}
    for key, books in numbers.items():
        known = [books[b] for b in REFERENCE if b in books]
        if len(known) >= 2:
            out[key] = float(np.median(known))
    return out


def _clip(value: float, kind: str) -> float:
    """Keep one odd number from moving things too far."""
    return float(np.clip(value, -LIMITS[kind], LIMITS[kind]))


def _sum_gap(middle: dict[Key, float], game: int, pid: int) -> float:
    """How far points + rebounds + assists sits from its three parts."""
    parts = [middle.get((game, pid, s)) for s in ("PTS", "REB", "AST")]
    whole = middle.get((game, pid, "PRA"))
    if whole is None or None in parts:
        return 0.0
    return _clip(float(np.log(whole / sum(parts) / FULL_LINE_SHARE)), "sum")


def _inputs(
    key: Key,
    middle: dict[Key, float],
    books: dict[str, float],
    hint: Hint | None,
    hours: float,
) -> tuple[float, ...]:
    """Describe one stat's market, in the order of INPUTS."""
    game, pid, stat = key
    away = [
        (
            _clip(float(np.log(books[b] / middle[key])), "book")
            if b in books
            else 0.0
        )
        for b in (*REFERENCE, *EXCHANGES)
    ]
    lean, foe = 0.0, 0.0
    if hint:
        lean = _clip(float(np.log(hint.projection / middle[key])), "lean")
        foe = _clip(hint.opponent - 1, "opp")
    gap = _sum_gap(middle, game, pid)
    sums = [gap if stat == s else 0.0 for s in ("PRA", "PTS", "REB")]
    return (*away, lean, lean * (hours >= NIGHT_HOURS), *sums, foe)


def read_market(
    quotes: list[Quote],
    hints: dict[Key, Hint],
    hours: dict[int, float],
    settings: Settings,
) -> dict[Key, Middle]:
    """Work out where the market should settle on every stat."""
    numbers, weights = book_numbers(quotes), settings.weights()
    middle, out = medians(numbers), {}
    for key, median in middle.items():
        game, pid, stat = key
        found = _inputs(key, middle, numbers[key], hints.get(key), hours[game])
        move = _clip(float(np.dot(weights, found)), "move")
        close = median * float(np.exp(move))
        tax = settings.over_tax(stat) * np.sqrt(close * CURVES[stat])
        books = tuple(b for b in REFERENCE if b in numbers[key])
        mean = max(MIN_MEAN, float(close + tax))
        out[key] = Middle(game, pid, stat, median, mean, books, found)
    return out


def price_up(quote: Quote, middle: Middle) -> list[Pick]:
    """Compare both sides of a quote with the market's number."""
    others = sum(book != quote.book for book in middle.books)
    if others < FEWEST_OTHERS:
        return []
    over = chance_over(quote.stat, middle.mean, quote.line)
    picks = []
    for side, odds, chance in (
        ("over", quote.over, over),
        ("under", quote.under, 1 - over),
    ):
        if odds and ODDS_RANGE[0] <= odds <= ODDS_RANGE[1]:
            picks.append(Pick(quote, side, odds, chance, chance * odds - 1))
    return picks


def in_time(book: str, hours: float) -> bool:
    """Game-day prices, stopping before the late ones that never paid."""
    kind = "exchange" if book in EXCHANGES else "book"
    return CUTOFF_HOURS[kind] <= hours < NIGHT_HOURS


def night_before(_: str, hours: float) -> bool:
    """Prices from the evening before, which are only tracked on paper."""
    return hours >= NIGHT_HOURS


def best_picks(
    quotes: list[Quote],
    market: dict[Key, Middle],
    hours: dict[int, float],
    side: str = "under",
    when: Callable[[str, float], bool] = in_time,
) -> list[Pick]:
    """The day's picks: one per player, at most three per game."""
    found = [
        pick
        for q in quotes
        if q.book in VENUES
        and (q.game_id, q.pid, q.stat) in market
        and when(q.book, hours[q.game_id])
        for pick in price_up(q, market[(q.game_id, q.pid, q.stat)])
        if pick.side == side and pick.value >= MIN_VALUE
    ]
    found.sort(key=lambda p: (-p.value, p.quote.pid, p.quote.book))
    players: set[tuple[int, int]] = set()
    per_game: dict[int, int] = {}
    out = []
    for pick in found:
        game, player = pick.quote.game_id, (pick.quote.game_id, pick.quote.pid)
        if player in players or per_game.get(game, 0) >= PER_GAME:
            continue
        players.add(player)
        per_game[game] = per_game.get(game, 0) + 1
        out.append(pick)
    return out
