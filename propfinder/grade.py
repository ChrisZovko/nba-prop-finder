"""Grade past boards, and learn how much the stats deserve to count.

For every finished line this compares three numbers: what the book's
price implied, what the model projected, and what happened. The best
"trust" is the share of the gap between model and book that reality
backed up. It starts near zero and has to be earned.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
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
LADDER_STEPS = np.arange(0.6, 1.11, 0.05)
MIN_LADDER = 40
MIN_SPREAD = 1.03
LONG_SHOTS = (0.05, 0.35)
FAVORITES = (0.65, 0.95)


def book_mean(price: Price, spread: float) -> float | None:
    """Expected output implied by a two-sided price."""
    if price.over is None or price.under is None:
        return None
    over, under = implied(price.over), implied(price.under)
    fair = over / (over + under)

    def miss(mean: float) -> float:
        return float(tail(np.array([mean]), spread, price.target)[0]) - fair

    return float(brentq(miss, *MEAN_RANGE))


def _tilt(pairs: list[tuple[Price, Price]], spread: float) -> float | None:
    """How much kinder a curve is to long shots than to favorites."""
    means = {main: book_mean(main, spread) for main, _ in pairs}
    curve = np.array(
        [
            tail(np.array([means[main]]), spread, alt.target)[0]
            for main, alt in pairs
        ]
    )
    needs = np.array([implied(alt.over) for _, alt in pairs])
    low = (needs > LONG_SHOTS[0]) & (needs < LONG_SHOTS[1])
    high = (needs > FAVORITES[0]) & (needs < FAVORITES[1])
    if not low.any() or not high.any():
        return None
    gap = curve - needs
    return float(gap[low].mean() - gap[high].mean())


def match_ladders(
    prices: list[Price], models: dict[str, StatModel]
) -> dict[str, StatModel]:
    """Fit each stat's curve so the book's cut is even at both ends.

    A curve that is too wide makes every long shot look like a bargain.
    """
    main = {
        (p.book, p.pid, p.stat): p
        for p in prices
        if p.over is not None and p.under is not None
    }
    pairs: dict[str, list[tuple[Price, Price]]] = {}
    for alt in prices:
        anchor = main.get((alt.book, alt.pid, alt.stat))
        if anchor and alt.under is None and alt.over is not None:
            pairs.setdefault(alt.stat, []).append((anchor, alt))
    out = dict(models)
    for stat, found in pairs.items():
        if len(found) < MIN_LADDER:
            continue
        options = []
        for step in LADDER_STEPS:
            spread = max(MIN_SPREAD, models[stat].spread * float(step))
            tilt = _tilt(found, spread)
            if tilt is not None:
                options.append((abs(tilt), spread))
        if options:
            best = round(min(options)[1], 4)
            out[stat] = replace(models[stat], book_spread=best)
    return out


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
                book_mean(price, models[stat].ladder),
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
