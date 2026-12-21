# NBA prop finder

Compares NBA player prop prices, including alternates, with an estimated
chance built from this season's games and tonight's lineups.

## Run it on your computer

    pip install -r requirements.txt
    python -m propfinder.refresh
    python -m http.server 8000 -d web

Then open http://localhost:8000.

## Put it online with automatic updates (free)

1. Create a GitHub repository and push this folder to it.
2. In the repository, open Settings, then Pages, and set Source to
   "GitHub Actions".
3. Open the Actions tab, choose "Refresh board" and press "Run workflow".

It then updates every half hour on game days. The site is public to anyone
with the link. Each person's bets stay in their own browser.

## Prices

With no key it uses DraftKings prices from ESPN's public feed. That feed is
undocumented and could change without notice.

For FanDuel and other books, add a key from The Odds API as a repository
secret named `ODDS_API_KEY` (Settings, Secrets and variables, Actions). Never
put the key in a file. When several books are loaded, the best price wins.
A full scan of all books costs up to about 23 credits per game, so slow the
schedule in `.github/workflows/refresh.yml` before adding a key.

## What is where

| File | Job |
|---|---|
| `propfinder/features.py` | Box scores into pre-game features |
| `propfinder/wide.py` | The wider inputs for the trained model |
| `propfinder/boost.py` | The trained model (boosted trees) |
| `propfinder/model.py` | Simple model, and turning projections into chances |
| `propfinder/odds.py` | Price feeds |
| `propfinder/board.py` | Builds `web/data.json` |
| `propfinder/refresh.py` | Runs the whole update |
| `propfinder/grade.py` | Grades past lines and learns how much to trust the model |
| `propfinder/train.py` | Retrains everything |
| `models/`, `params.json` | The trained model |
| `web/` | The site, including the same scoring in the browser |
| `archive/` | Every price seen, plus `graded.csv` with results |

## It learns from results

Each refresh saves the prices and projections it saw. Once a night is over it
compares book, model and result for every main line, then sets how much the
stats count on the site. That starts at the 10% minimum and only rises if the
model proves it adds something the book missed.

Retrain once a season, or after changing inputs:

    python -m propfinder.train 2021 2022 2023 2024 2025 2026

## How good is it

Trained on 128,000 player games from 2020-21 to 2025-26. A version trained
without 2025-26 and this season was well calibrated on this season's games:
calls near 75% came in about 76% of the time.

Against 766 real DraftKings lines from three nights in December 2026, it has
not shown an edge. The best weight for the model, given the book's price, was
about zero. $1 bets on 5-point gaps lost $21.51 over 211 bets.

## Tests

    python -m pytest

Node is needed for the tests that compare the site with Python.
