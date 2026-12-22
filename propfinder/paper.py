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
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from propfinder.feeds import VENUES
from propfinder.market import (
    CURVES,
    NIGHT_HOURS,
    PER_GAME,
    Key,
    Middle,
    Pick,
    Settings,
    chance_over,
)
from propfinder.model import tail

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
BIGGEST_MOVE = 0.4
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
    """Write down new picks, still at most three per game and side.

    Picks from the night before are counted apart from game-day ones.
    """
    past = [
        (r.game_id, r.side, r.window == NIGHT, r.pid) for r in log.itertuples()
    ]
    seen, count = set(past), Counter(row[:3] for row in past)
    rows = []
    for pick in picks:
        q = pick.quote
        part = window(when.hours[q.game_id])
        game = (q.game_id, pick.side, part == NIGHT)
        if (*game, q.pid) in seen:
            continue
        if count[game] >= PER_GAME:
            continue
        count[game] += 1
        rows.append(
            {
                "date": when.dates[q.game_id],
                "flagged": when.now.isoformat(timespec="minutes"),
                "window": part,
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


def save_scan(
    folder: Path, market: dict[Key, Middle], when: Moment
) -> list[Path]:
    """Keep the first early scan and the last late one for each game."""
    parts: dict[tuple[str, str], dict[str, dict]] = {}
    for (game, pid, stat), middle in market.items():
        spot = (when.dates[game], window(when.hours[game]))
        row = asdict(middle) | {"hours": round(when.hours[game], 2)}
        row["books"] = len(middle.books)
        row["inputs"] = [round(v, 4) for v in middle.inputs]
        row["median"], row["mean"] = (
            round(middle.median, 3),
            round(middle.mean, 3),
        )
        parts.setdefault(spot, {})[f"{game}|{pid}|{stat}"] = row
    changed = []
    for (date, part), rows in parts.items():
        path = folder / _name(date, part)
        old = _load(path)
        both = old | rows if part == LATE else rows | old
        if both != old:
            text = json.dumps(both, separators=(",", ":"))
            path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
            changed.append(path)
    return changed


def _closing(folder: Path, date: str) -> dict[str, dict]:
    """The last look at each stat that enough books were pricing."""
    late = _load(folder / _name(date, LATE))
    return {k: v for k, v in late.items() if v["books"] >= FEWEST_BOOKS}


def _untaxed_chance(row: dict, line: float, tax: float) -> float:
    """Chance of the over at the closing number, less the over tax."""
    median, stat = row["median"], row["stat"]
    mean = median + tax * float(np.sqrt(median * CURVES[stat]))
    return chance_over(stat, mean, line)


def grade(
    log: pd.DataFrame,
    folder: Path,
    results: dict[tuple[int, int, str], float],
    finished: set[int],
    settings: Settings,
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
            over = _untaxed_chance(row, bet.line, settings.over_tax(bet.stat))
            chance = over if bet.side == "over" else 1 - over
            log.loc[i, "close_value"] = round(chance * bet.odds - 1, 4)
    return log


def learn(
    settings: Settings,
    folder: Path,
    date: str,
    results: dict[tuple[int, int, str], float],
) -> bool:
    """Add one finished day to the running totals."""
    late = _closing(folder, date)
    if date in settings.days or not late:
        return False
    for part in EARLY:
        for key, row in _load(folder / _name(date, part)).items():
            if key not in late:
                continue
            move = float(np.log(late[key]["median"] / row["median"]))
            if abs(move) < BIGGEST_MOVE:
                x = np.array(row["inputs"])
                settings.left = settings.left + np.outer(x, x) / len(EARLY)
                settings.right = settings.right + x * move / len(EARLY)
    for row in late.values():
        _learn_tax(settings, row, results)
    settings.days.append(date)
    return True


def _learn_tax(settings: Settings, row: dict, results: dict) -> None:
    """Record how often results reached the closing number."""
    actual = results.get((row["game_id"], row["pid"], row["stat"]))
    if actual is None:
        return
    stat, target = row["stat"], max(1, round(row["median"]))
    mean = np.array([row["median"]])
    expected = float(tail(mean, CURVES[stat], target)[0])
    total = settings.tax[stat]
    total[0] = round(total[0] + float(actual >= target) - expected, 4)
    total[1] += 1


def _range(done: pd.DataFrame) -> list[float]:
    """Likely range of the true return, resampling whole games."""
    games = done.groupby("game_id").profit.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(0)
    picked = rng.integers(0, len(games), (BOOTSTRAPS, len(games)))
    totals = games[picked].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def shown(log: pd.DataFrame, side: str) -> pd.DataFrame:
    """The picks the site put forward, without the night-before ones."""
    return log[(log.side == side) & (log.window != NIGHT)]


def summary(log: pd.DataFrame, side: str) -> dict:
    """The record so far, for the site."""
    mine = shown(log, side)
    done = mine[mine.profit.notna() & mine.actual.notna()]
    out: dict = {"bets": len(done), "open": int(mine.profit.isna().sum())}
    if len(done):
        out |= {
            "since": str(mine.date.min()),
            "won": int((done.profit > 0).sum()),
            "profit": round(float(done.profit.sum()), 2),
            "range": _range(done),
        }
        known = done.close_value.dropna()
        if len(known):
            out["close"] = round(float(known.mean()), 4)
    return out


def recent(log: pd.DataFrame, side: str) -> list[list]:
    """The newest graded picks, for the site."""
    mine = shown(log, side)
    done = mine[mine.actual.notna()].tail(RECENT)
    return [
        [
            r.date,
            r.name_,
            r.stat,
            r.line,
            VENUES.get(r.book, r.book),
            r.odds,
            r.actual,
            r.profit,
        ]
        for r in done.rename(columns={"name": "name_"}).iloc[::-1].itertuples()
    ]
