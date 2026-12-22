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

It then updates about every half hour. GitHub can start runs late. The site is public to anyone
with the link. Each person's bets stay in their own browser.

## Switch on Best bets (free)

The Best bets page compares many sportsbooks at once, which needs a price key.

1. Go to https://prop-line.com, enter an email and copy the key. The free
   plan allows 1,000 requests a day and asks for no card.
2. In this repository open Settings, then "Secrets and variables", then
   Actions. Press "New repository secret".
3. Name it `PROPLINE_KEY`, paste the key as the value and save.
4. Open the Actions tab, choose "Refresh board" and press "Run workflow".

Never put a key in a file or a chat. A key from The Odds API also works, as
`ODDS_API_KEY`. That service charges per market, so its credits are spread
evenly over the month. With both keys, the two sets of prices are combined.

With no key the site shows DraftKings prices from ESPN's public feed. That
feed is undocumented and could change without notice.

## What is where

| File | Job |
|---|---|
| `propfinder/features.py` | Box scores into pre-game features |
| `propfinder/wide.py` | The wider inputs for the trained model |
| `propfinder/boost.py` | The trained model (boosted trees) |
| `propfinder/model.py` | Simple model, and turning projections into chances |
| `propfinder/odds.py` | DraftKings prices from ESPN |
| `propfinder/feeds.py` | Prices from many books at once |
| `propfinder/market.py` | The Best bets rule |
| `propfinder/paper.py` | The paper record, and learning from each day |
| `propfinder/value.py` | Runs the Best bets scan |
| `propfinder/board.py` | Builds `web/data.json` |
| `propfinder/refresh.py` | Runs the whole update |
| `propfinder/grade.py` | Grades past lines and learns how much to trust the model |
| `propfinder/train.py` | Retrains everything |
| `models/`, `params.json` | The trained model |
| `market.json` | What the Best bets rule has learned |
| `web/` | The site, including the same scoring in the browser |
| `archive/` | Saved prices, `graded.csv`, and `paper.csv` with every pick |

## The Best bets rule

1. Turn every book's line and price into the number it expects.
2. Take the middle of the books. Move it the way closing numbers tend to
   move, toward the sharper books and a little toward our own projection.
3. Allow for overs costing about 1 to 2 points more than they should.
4. Flag an under when a price returns at least 3% on that basis. Keep one
   pick per player and three per game. Use game-day prices only, and stop
   five hours before tip-off, or two hours on the exchanges.

Every pick goes into `archive/paper.csv` at the price it had when first seen.
Picks from the night before are saved there too, but not shown on the site.
It is graded against the result and against the last prices before tip-off.
Finished days are added to `market.json`, so the rule keeps learning.

## Does it make money

Tested on real prices, judging each day with only what was known before it:

| Test | Picks | Return per $1 | Likely range |
|---|---|---|---|
| This season, Nov 8 to Dec 20, 2026 | 1,247 | +2.8% | -3.3% to +8.7% |
| - Novig and ProphetX, about 6 hours out | 479 | +6.7% | -2.9% to +16.0% |
| - Sportsbooks in the morning | 616 | +2.8% | -5.0% to +10.2% |
| - Sportsbooks the night before | 152 | -9.5% | -26.0% to +6.2% |
| All 1,247 against the last prices | | +4.8% | +4.1% to +5.5% |
| 2023-24 to 2025-26, simple version | 503 | +11.4% | +2.3% to +20.4% |
| A typical sportsbook prop | | -6.6% | |

It is promising, not proven. The first range still includes losing, and picks
since November 16 only broke even. That test took its over allowance from
earlier seasons alone. The live rule also uses this season's results, which
would have returned +4.0% on 1,101 picks. The older picks had already been
filtered by another bettor's model. The return has fallen every season.
Exchange prices may only be good for small amounts.

What did not work: overs, late sportsbook prices, betting on our own
projection alone, chasing prices after the market moves, arbitrage, and Kalshi
after its fee.

The main board is a research tool and has shown no edge. On 766 DraftKings
lines, $1 bets on its 5-point gaps lost $21.51 over 211 bets. How much its
stats count is learned from `archive/graded.csv`.

Retrain the projections once a season, or after changing inputs:

    python -m propfinder.train 2021 2022 2023 2024 2025 2026

## Thanks

The rule was tested on prices these public projects shared: NBA-Props by
KyShiesty919, nba-odds by darcyedmiston, NBA-model by bviolino93, and the
props backtest by blip123711. The nba-props notes by merrittocratic helped
decide what to test. Box scores come from SportsDataverse. None of their code
or data is in this repository.

## Tests

    python -m pytest

Node is needed for the tests that compare the site with Python.
