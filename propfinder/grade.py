"""Grade past boards, and learn how much the stats deserve to count.

For every finished line this compares three numbers: what the book's
price implied, what the model projected, and what happened. The best
"trust" is the share of the gap between model and book that reality
backed up. It starts near zero and has to be earned.
"""

from __future__ import annotations

import gzip
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from propfinder.features import STATS
from propfinder.model import StatModel, tail
from propfinder.odds import Price, implied

COLUMNS = (
    "date",
    "game_id",
    "pid",
    "stat",
    "target",
    "book",
    "model",
    "actual",
    "spread",
)
PRIOR_LINES = 1000
TRUST_RANGE = (0.10, 0.50)
MEAN_RANGE = (0.01, 90.0)


def book_mean(price: Price, spread: float) -> float | None:
    """Expected output implied by a two-sided price."""
    if price.over is None or price.under is None:
        return None
    over, under = implied(price.over), implied(price.under)
    fair = over / (over + under)

    def miss(mean: float) -> float:
        return float(tail(np.array([mean]), spread, price.target)[0]) - fair

    return float(brentq(miss, *MEAN_RANGE))


def write_snapshot(
    folder: Path,
    now: datetime,
    date: str,
    prices: list[Price],
    projections: dict[str, dict[str, float]],
) -> None:
    """Save the prices and projections seen at one moment."""
    folder.mkdir(parents=True, exist_ok=True)
    body = {
        "date": date,
        "taken": now.isoformat(),
        "projections": projections,
        "prices": [list(vars(p).values()) for p in prices],
    }
    path = folder / f"{date}_{now:%m%d%H%M}.json.gz"
    text = json.dumps(body, separators=(",", ":"))
    path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))


def _last_look(paths: list[Path], tips: dict[int, pd.Timestamp]) -> dict:
    """Keep each line as it stood in the last snapshot before tip-off."""
    latest: dict[tuple, tuple[Price, float]] = {}
    for path in sorted(paths):
        body = json.loads(gzip.decompress(path.read_bytes()))
        taken = pd.Timestamp(body["taken"])
        for row in body["prices"]:
            price = Price(*row)
            tip = tips.get(price.game_id)
            mean = body["projections"].get(str(price.pid), {}).get(price.stat)
            if tip is None or taken >= tip or mean is None:
                continue
            if price.under is not None and price.over is not None:
                key = (price.game_id, price.pid, price.stat)
                latest[key] = (price, mean)
    return latest


def grade_day(
    date: str,
    paths: list[Path],
    games: pd.DataFrame,
    tips: dict[int, pd.Timestamp],
    models: dict[str, StatModel],
) -> pd.DataFrame:
    """Compare one day's last prices and projections with the results."""
    day = games[games.date == date].set_index(["game_id", "pid"])
    rows = []
    for (game, pid, stat), (price, mean) in _last_look(paths, tips).items():
        if (game, pid) not in day.index:
            continue
        spread = models[stat].spread
        rows.append(
            (
                date,
                game,
                pid,
                stat,
                price.target,
                book_mean(price, spread),
                mean,
                float(day.loc[(game, pid), stat]),
                spread,
            )
        )
    return pd.DataFrame(rows, columns=list(COLUMNS))


def update(
    folder: Path,
    games: pd.DataFrame,
    schedule: pd.DataFrame,
    models: dict[str, StatModel],
) -> pd.DataFrame:
    """Grade any finished day that has not been graded yet."""
    ledger = folder / "graded.csv"
    graded = pd.read_csv(ledger, dtype={"date": str})
    done = set(graded.date)
    by_day: dict[str, list[Path]] = {}
    for path in folder.glob("*.json.gz"):
        by_day.setdefault(path.name[:10], []).append(path)
    for date, paths in sorted(by_day.items()):
        today = schedule[schedule.game_date.astype(str) == date]
        finished = len(today) and today.status_type_completed.all()
        if date in done or not finished:
            continue
        tips = {
            int(r.game_id): pd.Timestamp(r.game_date_time)
            for r in today.itertuples()
        }
        fresh = grade_day(date, paths, games, tips, models)
        if len(fresh):
            graded = pd.concat([graded, fresh], ignore_index=True)
    graded.to_csv(ledger, index=False)
    return graded


def learn_trust(graded: pd.DataFrame) -> dict[str, float]:
    """Weigh the model against the book using every graded line."""
    lean = graded.model - graded.book
    moved = graded.actual - graded.book
    weight = 1 / (graded.book * graded.spread)
    signal = float((weight * lean * moved).sum())
    size = float((weight * lean**2).sum())
    prior = size / max(len(graded), 1) * PRIOR_LINES
    raw = signal / size if size else 0.0
    steady = signal / (size + prior) if size else 0.0
    return {
        "trust": round(float(np.clip(steady, *TRUST_RANGE)), 3),
        "raw": round(raw, 3),
        "lines": len(graded),
        "nights": int(graded.date.nunique()),
    }


def projections_from(rows: dict[int, dict[str, float]]) -> dict:
    """Shape projections for a snapshot, keyed by text ids."""
    return {
        str(pid): {s: round(v, 3) for s, v in stats.items() if s in STATS}
        for pid, stats in rows.items()
    }
