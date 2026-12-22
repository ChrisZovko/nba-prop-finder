"""Fit each stat's curve to a book's own alternate lines."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from propfinder.model import StatModel, tail
from propfinder.odds import Price, implied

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
