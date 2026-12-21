"""Retrain everything: python -m propfinder.train 2021 2022 ... 2026

The last season named is held back to calibrate the chances, then used
in the final fit. Name at least three finished seasons.
"""

from __future__ import annotations

import sys

import pandas as pd

from propfinder import boost, model, wide
from propfinder.features import load_games
from propfinder.refresh import ROOT, SOURCE, download

DEFAULT_SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]


def season_rows(year: int) -> pd.DataFrame:
    """Download one season and build its training rows."""
    path = download(
        f"{SOURCE}/player_box/parquet/player_box_{year}.parquet",
        ROOT / "data" / f"box_{year}.parquet",
    )
    return wide.build_wide_rows(load_games(str(path)))


def main() -> None:
    """Train, calibrate on the newest season, then refit on all."""
    years = [int(arg) for arg in sys.argv[1:]] or DEFAULT_SEASONS
    rows = [season_rows(year) for year in years]
    everything = pd.concat(rows, ignore_index=True)
    held = boost.train(pd.concat(rows[:-1], ignore_index=True))
    newest = rows[-1][rows[-1].min_mean >= boost.TREE_MIN_MINUTES]
    simple = model.fit(pd.concat(rows[-2:], ignore_index=True))
    fitted = boost.calibrate(held, newest.reset_index(drop=True), simple)
    model.save(fitted, str(ROOT / "params.json"))
    boost.save(boost.train(everything), ROOT / "models")


if __name__ == "__main__":
    main()
