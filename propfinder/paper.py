"""Keep score on paper, and learn from every finished day.

Each pick is written down the first time it appears, at the price it
had. After the game it is graded twice: against the result, and against
where the market finished. Nothing is ever removed or edited to look
better, which makes this the honest test of whether the picks pay.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from propfinder import market
from propfinder.feeds import VENUES
from propfinder.learner import Learner
from propfinder.market import NIGHT_HOURS, PER_GAME, Key, Middle, Pick

COLUMNS = (
    "date",
    "flagged",
    "window",
    "hours",
    "game_id",
    "pid",
    "name",
    "stat",
    "side",
    "line",
    "book",
    "odds",
    "chance",
    "value",
    "close_value",
    "actual",
    "profit",
)
NUMBERS = ("close_value", "actual", "profit")
NIGHT, MORNING, LATE = "night", "morning", "late"
EARLY = (NIGHT, MORNING)
LATE_HOURS = 3.0
FEWEST_BOOKS = 3
RECENT = 40
BOOTSTRAPS = 2000


@dataclass(frozen=True)
class Moment:
    """When a scan happened, and how far off each game was."""

    now: datetime
    dates: dict[int, str]
    hours: dict[int, float]


def window(hours: float) -> str:
    """Name the part of the day a price came from."""
    if hours >= NIGHT_HOURS:
        return NIGHT
    return MORNING if hours >= LATE_HOURS else LATE


def read_log(path: Path) -> pd.DataFrame:
    """Load the paper bets, or start an empty list."""
    if not path.exists():
        return pd.DataFrame(columns=list(COLUMNS))
    log = pd.read_csv(path, dtype={"date": str})
    return log.astype(dict.fromkeys(NUMBERS, float))


def add_picks(
    log: pd.DataFrame, picks: list[Pick], names: dict[int, str], when: Moment
) -> pd.DataFrame:
    """Write down new picks, one per player and at most three per game."""
    seen, count = set(zip(log.game_id, log.pid)), Counter(log.game_id)
    rows = []
    for pick in picks:
        q = pick.quote
        if (q.game_id, q.pid) in seen or count[q.game_id] >= PER_GAME:
            continue
        count[q.game_id] += 1
        rows.append(
            {
                "date": when.dates[q.game_id],
                "flagged": when.now.isoformat(timespec="minutes"),
                "window": window(when.hours[q.game_id]),
                "hours": round(when.hours[q.game_id], 1),
                "game_id": q.game_id,
                "pid": q.pid,
                "name": names.get(q.pid, ""),
                "stat": q.stat,
                "side": pick.side,
                "line": q.line,
                "book": q.book,
                "odds": round(pick.odds, 4),
                "chance": round(pick.chance, 4),
                "value": round(pick.value, 4),
            }
        )
    if not rows:
        return log
    fresh = pd.DataFrame(rows, columns=list(COLUMNS))
    return pd.concat([log, fresh], ignore_index=True) if len(log) else fresh


def _load(path: Path) -> dict[str, dict]:
    """Read one saved scan, keyed by game, player and stat."""
    if not path.exists():
        return {}
    return json.loads(gzip.decompress(path.read_bytes()))


def _name(date: str, part: str) -> str:
    """File name for one part of one day."""
    return f"market_{date}_{part}.json.gz"


def save_scan(folder: Path, found: dict[Key, Middle], when: Moment) -> None:
    """Keep the first early scan and the last late one for each game."""
    parts: dict[tuple[str, str], dict[str, dict]] = {}
    for (game, pid, stat), middle in found.items():
        spot = (when.dates[game], window(when.hours[game]))
        parts.setdefault(spot, {})[f"{game}|{pid}|{stat}"] = {
            "median": round(middle.median, 3),
            "mine": round(middle.mine, 3),
            "spread": round(middle.spread, 3),
            "books": len(middle.books),
            "hours": round(when.hours[game], 2),
        }
    for (date, part), rows in parts.items():
        path = folder / _name(date, part)
        old = _load(path)
        both = old | rows if part == LATE else rows | old
        if both != old:
            text = json.dumps(both, separators=(",", ":"))
            path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))


def _closing(folder: Path, date: str) -> dict[str, dict]:
    """The last look at each stat that enough books were pricing."""
    late = _load(folder / _name(date, LATE))
    return {k: v for k, v in late.items() if v["books"] >= FEWEST_BOOKS}


def grade(
    log: pd.DataFrame,
    folder: Path,
    results: dict[tuple[int, int, str], float],
    finished: set[int],
) -> pd.DataFrame:
    """Fill in results and closing values for finished games."""
    log = log.copy()
    closings: dict[str, dict[str, dict]] = {}
    waiting = log.profit.isna() & log.game_id.isin(finished)
    for i in log.index[waiting]:
        bet = log.loc[i]
        actual = results.get((bet.game_id, bet.pid, bet.stat))
        if actual is None:
            log.loc[i, "profit"] = 0.0
            continue
        won = (actual > bet.line) == (bet.side == "over")
        log.loc[i, "actual"] = actual
        log.loc[i, "profit"] = round(bet.odds - 1, 4) if won else -1.0
        if bet.date not in closings:
            closings[bet.date] = _closing(folder, bet.date)
        row = closings[bet.date].get(f"{bet.game_id}|{bet.pid}|{bet.stat}")
        if row:
            over = market.chance_over(bet.stat, row["median"], bet.line)
            chance = over if bet.side == "over" else 1 - over
            log.loc[i, "close_value"] = round(chance * bet.odds - 1, 4)
    return log


def learn(
    rule: Learner,
    folder: Path,
    date: str,
    results: dict[tuple[int, int, str], float],
) -> bool:
    """Teach the rule one finished day, from its earliest prices."""
    if date in rule.days:
        return False
    rows, over = [], []
    scans = [_load(folder / _name(date, part)) for part in EARLY]
    for key, row in (scans[1] | scans[0]).items():
        game, pid, stat = key.split("|")
        actual = results.get((int(game), int(pid), stat))
        if actual is None or row["books"] < FEWEST_BOOKS:
            continue
        line = max(0.5, float(np.floor(row["median"])) + 0.5)
        middle = Middle(
            int(game),
            int(pid),
            stat,
            row["median"],
            row["mine"],
            row["spread"],
            (),
        )
        rows.append(market.inputs(middle, [line])[0])
        over.append(float(actual > line))
    if not rows:
        return False
    rule.learn(np.array(rows), np.array(over))
    rule.days.append(date)
    return True


def _range(done: pd.DataFrame) -> list[float]:
    """Likely range of the true return, resampling whole games."""
    games = done.groupby("game_id").profit.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(0)
    picked = rng.integers(0, len(games), (BOOTSTRAPS, len(games)))
    totals = games[picked].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def summary(log: pd.DataFrame) -> dict:
    """The record so far, for the site."""
    done = log[log.profit.notna() & log.actual.notna()]
    out: dict = {"bets": len(done), "open": int(log.profit.isna().sum())}
    if len(done):
        out |= {
            "since": str(log.date.min()),
            "won": int((done.profit > 0).sum()),
            "profit": round(float(done.profit.sum()), 2),
            "range": _range(done),
        }
        known = done.close_value.dropna()
        if len(known):
            out["close"] = round(float(known.mean()), 4)
    return out


def recent(log: pd.DataFrame) -> list[list]:
    """The newest graded picks, for the site."""
    done = log[log.actual.notna()].tail(RECENT).iloc[::-1]
    shown = done.assign(book=done.book.map(lambda b: VENUES.get(b, b)))
    keep = ["date", "name", "stat", "side", "line", "book"]
    keep += ["odds", "actual", "profit"]
    return shown[keep].to_numpy().tolist()
