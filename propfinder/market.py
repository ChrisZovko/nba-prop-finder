"""Find sportsbook prices that are out of step.

1. Read each book's expected number from its line and its price.
2. Take the middle of the books, and our own projection next to it.
3. Turn both into a chance at every line on offer, weighed the way past
   results say they should be.
4. Compare that chance with the price.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from propfinder.feeds import BOOKS, EXCHANGES, OFFSHORE, VENUES, Quote
from propfinder.learner import Learner, log_odds
from propfinder.model import tail

CURVES = {"PTS": 3.0, "REB": 1.27, "AST": 1.16, "FG3M": 1.07, "PRA": 2.5}
GRID = np.concatenate(
    [
        np.arange(0.05, 3, 0.01),
        np.arange(3, 12, 0.02),
        np.arange(12, 70, 0.05),
    ]
)
REFERENCE = tuple(BOOKS | EXCHANGES | OFFSHORE)
BALANCED = (0.25, 0.75)
BOOK_CUT = (-0.02, 0.20)
NIGHT_HOURS = 14.0
FEWEST_OTHERS = 3
ODDS_RANGE = (1.5, 3.0)
MIN_VALUE = 0.03
PER_GAME = 3
CUTOFF_HOURS = {"book": 5.0, "exchange": 2.0}

Key = tuple[int, int, str]


@dataclass(frozen=True)
class Middle:
    """Where the books, and we, put one player's stat."""

    game_id: int
    pid: int
    stat: str
    median: float
    mine: float
    spread: float
    books: tuple[str, ...]


@dataclass(frozen=True)
class Pick:
    """One price that looks better than it should."""

    quote: Quote
    side: str
    odds: float
    chance: float
    value: float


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
    """The middle of every book and exchange that prices a stat."""
    return {
        key: float(np.median([books[b] for b in REFERENCE if b in books]))
        for key, books in numbers.items()
        if any(b in books for b in REFERENCE)
    }


def input_names() -> list[str]:
    """Name the inputs of the rule that weighs us against the books."""
    return ["side", "mine", "books", *CURVES]


def inputs(middle: Middle, lines: list[float]) -> np.ndarray:
    """Describe the chance of beating each line, by us and by the books."""
    kind = [float(middle.stat == s) for s in CURVES]
    rows = []
    for line in lines:
        mine = tail(np.array([middle.mine]), middle.spread, reach(line))[0]
        books = chance_over(middle.stat, middle.median, line)
        rows.append([1, float(log_odds(mine)), float(log_odds(books)), *kind])
    return np.array(rows, float)


def chance_at(middle: Middle, line: float, rule: Learner) -> float:
    """Our best estimate of the chance of beating a line."""
    return float(rule.chance(inputs(middle, [line]))[0])


def price_up(quote: Quote, middle: Middle, rule: Learner) -> list[Pick]:
    """Compare both sides of a quote with our chance."""
    others = sum(book != quote.book for book in middle.books)
    if others < FEWEST_OTHERS:
        return []
    over = chance_at(middle, quote.line, rule)
    return [
        Pick(quote, side, odds, chance, chance * odds - 1)
        for side, odds, chance in (
            ("over", quote.over, over),
            ("under", quote.under, 1 - over),
        )
        if odds and ODDS_RANGE[0] <= odds <= ODDS_RANGE[1]
    ]


def in_time(book: str, hours: float) -> bool:
    """Early prices only. Close to tip-off the edge was gone in testing."""
    return hours >= CUTOFF_HOURS["exchange" if book in EXCHANGES else "book"]


def best_picks(
    quotes: Iterable[Quote],
    market: dict[Key, Middle],
    hours: dict[int, float],
    rule: Learner,
) -> list[Pick]:
    """The best prices: one per player, at most three per game."""
    found = [
        pick
        for q in quotes
        if q.book in VENUES
        and (q.game_id, q.pid, q.stat) in market
        and in_time(q.book, hours[q.game_id])
        for pick in price_up(q, market[(q.game_id, q.pid, q.stat)], rule)
        if pick.value >= MIN_VALUE
    ]
    found.sort(key=lambda p: (-p.value, p.quote.pid, p.quote.book))
    players: set[int] = set()
    games: Counter[int] = Counter()
    out = []
    for pick in found:
        game, pid = pick.quote.game_id, pick.quote.pid
        if pid not in players and games[game] < PER_GAME:
            players.add(pid)
            games[game] += 1
            out.append(pick)
    return out
