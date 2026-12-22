# NBA prop finder

Checks every NBA player prop it can find against a trained model, then shows
the ones that look mispriced: PrizePicks slips first, sportsbook prices next.
Live at https://chriszovko.github.io/nba-prop-finder/.

## Put it on an iPhone

1. Open the link above in Safari.
2. Tap Share, then "Add to Home Screen", then Add.

It opens like an app and keeps the last board when there is no signal.

## Switch on Best bets (free)

PrizePicks works without this. Best bets compares many sportsbooks at once,
which needs a price key.

1. Go to https://prop-line.com, enter an email and copy the key. The free
   plan allows 1,000 requests a day and asks for no card.
2. In this repository open Settings, then "Secrets and variables", then
   Actions. Press "New repository secret".
3. Name it `PROPLINE_KEY`, paste the key as the value and save.
4. Open the Actions tab, choose "Refresh board" and press "Run workflow".

Never put a key in a file or a chat. A key from The Odds API also works, as
`ODDS_API_KEY`. That service charges per market, so its credits are spread
evenly over the month.

## If it stops updating

The board is set to rebuild every half hour from 7 AM to 1 AM Eastern, but
GitHub often starts these late or skips them. The page says so if nothing has
run for ten hours. To run it yourself, open the Actions tab, choose "Refresh
board" and press "Run workflow".

The page also looks after itself between updates. When you open it, it:

- reads the morning's PrizePicks lines and rates them with the last
  projections it has
- checks the injury list, and hides a team's picks if a regular has dropped
  out or come back since those projections were made

## How it works

1. **Memory.** `memory.py` replays every box score since 2011-12. Older games
   fade at five different speeds, and last season counts for less. Before a
   game it describes each player in about 260 numbers.
2. **Projection.** `projector.py` predicts minutes first, then 14 box-score
   counts. Each is the average of boosted trees and six small neural
   networks, trained only on finished seasons.
3. **The books' knowledge.** `evidence.py` compares our numbers with the
   books' and moves every stat. A points line above ours also raises shots,
   free throws and turnovers. That is how PrizePicks' odder stats get checked.
4. **Weighing.** `learner.py` is a small rule that says how far to trust each
   gap. It started from past results and updates after every finished day.
5. **Picks.** `pickem.py` keeps each player's best PrizePicks line.
   `market.py` keeps sportsbook prices worth 3% or more, at most three per
   game, and stops five hours before tip-off (two on the exchanges).
6. **Moved lines.** Lines change after the morning copy. Type the line your
   app shows into the slip and its chance is worked out again.
7. **Record.** Every pick is saved in `archive/` at the line or price it had,
   then graded. PrizePicks picks count only if they were shown within four
   hours of the line being seen. If they stop paying, the chances shown fall
   and the page empties itself.
8. **Games.** `games.py` rates every team's offense, defense and pace, adds up
   the players expected to suit up and calls the score.

## Does it work

Every test judged each day using only what was known before it. Ranges are
95%, resampling whole games or days. The rows marked "this app" ran the code
in this repository, morning by morning, with rules that started from scratch.

**PrizePicks, October 28 to December 20, 2026** (lines from about 7 AM)

| What | Count | Result | Likely range |
|---|---|---|---|
| Picks, this app | 1,956 | 57.9% hit | 55.7% to 60.3% |
| - before any sportsbook has posted | 1,901 | 56.4% hit | 54.2% to 58.7% |
| Needed for a 6-pick Flex | | 54.2% | |
| Every 6-pick Flex slip, this app | 347 | $1.29 back per $1 | $0.95 to $1.66 |

The hit rate alone points to about $1.39 back per $1. Slips swing a lot: an
earlier run with nearly the same hit rate, on slightly different picks,
returned $1.74.

What to keep in mind:

- The sportsbook numbers in the first row are from 8:45 AM, later than the
  lines. The second row uses none, so the truth is likely between the two.
- The rule's settings were chosen while looking at these same months.
- Nobody recorded whether Less was open on every line, or what each state pays.
- The test did not know that day's injury news. The live app does.

**Sportsbooks**

| What | Bets | Return per $1 | Likely range |
|---|---|---|---|
| 8:45 AM prices, the live rule, this app | 764 | +6.3% | -0.4% to +13.0% |
| 8:45 AM, everything worth 2% or more | 3,158 | +4.1% | +0.5% to +7.6% |
| - FanDuel and DraftKings only | 1,826 | +6.3% | +1.8% to +11.0% |
| Prices from the night before | 487 | +7.9% | -0.7% to +16.1% |
| Prices within 5 hours of tip-off | 1,386 | -1.2% | about -7% to +4% |
| 2023-24 to 2025-26, average prices | 3,892 | -1.2% | -4.7% to +3.1% |
| - shopping for prices 2.5 points better | 7,814 | +2.3% | -0.4% to +4.9% |
| - also knowing who was dressed | 9,827 | +4.5% | +2.0% to +7.0% |
| A typical sportsbook prop | | -6.6% | |

The older seasons are a harder test: prices from about two hours before
tip-off, against projections made without that day's news. The live app sits
between the last two of those lines, because it knows the injury list but not
every late scratch.

**How good are the projections?** On the five main stats they miss by 0.2% to
1.9% more than the books' own morning numbers. Averaged with the books they are
level or slightly better. The edge comes from weighing the two, and from lines
that are off, not from knowing more than the books.

By period the PrizePicks picks hit 60%, 56% and 57% (through mid-November, late
November, December). The sportsbook rule returned 3.6%, 9.5% and 5.6%.

**How good are the game calls?** On 7,758 games from the 2021 to 2026 seasons,
each called with earlier seasons only:

| | Our model alone | Closing line |
|---|---|---|
| Average miss, final margin | 10.8 points | 10.6 points |
| Average miss, total points | 14.6 points | 14.2 points |
| Picked the winner | 66.6% | 67.8% |

**What did not work:** late prices, betting on our projection alone, chasing
prices after they move, arbitrage, and Kalshi after its fee. Betting spreads
and totals lost 4% to 10% wherever we disagreed with the line. Putting
PrizePicks picks from the same game together did not help either: 8,500 such
pairs landed together no more often than chance.

People who win this way often get their entry or bet sizes cut.

## Run it on a computer

    pip install -r requirements.txt
    python -m propfinder.refresh
    python -m http.server 8000 -d web

Then open http://localhost:8000. The online copy updates about every half
hour through GitHub Actions, though GitHub can start runs late. The site is
public to anyone with the link. Each person's bets stay in their own browser.

To retrain once a season, or after changing the inputs:

    pip install -r requirements-train.txt
    python -m propfinder.train
    pytest

## What is where

| File | Job |
|---|---|
| `propfinder/refresh.py` | Runs the whole update |
| `propfinder/history.py`, `records.py`, `memory.py` | Box scores into inputs |
| `propfinder/tonight.py`, `projector.py` | Projections for upcoming games |
| `propfinder/train.py` | Retrains the models in `models/` |
| `propfinder/games.py`, `outlook.py` | Scores, winners and the Games page |
| `propfinder/evidence.py`, `learner.py` | Weighing us against the books |
| `propfinder/pickem.py` | PrizePicks lines, slips and record |
| `propfinder/market.py`, `paper.py` | Sportsbook picks and record |
| `propfinder/value.py` | Ties the prices, rules and records together |
| `propfinder/feeds.py`, `odds.py` | Price services and ESPN |
| `propfinder/board.py`, `features.py`, `model.py`, `ladders.py` | All lines page, and "what if he sits" |
| `rules.json` | Everything learned about how far to trust a gap |
| `web/` | The site. `engine.js` is the math, `proof.js` the test results it quotes |
| `archive/` | Saved prices, `pickem.csv` and `paper.csv` with every pick |

## Where the data comes from

- Box scores, schedules and closing lines: [sportsdataverse hoopR](https://github.com/sportsdataverse/hoopR-nba-data)
- Daily PrizePicks lines: [enkday/prizepicks-data-mirror](https://github.com/enkday/prizepicks-data-mirror), which publishes them for others to use
- DraftKings lines, game lines and injuries: ESPN's public feeds, which are undocumented and could change
- Other prices: PropLine and The Odds API, with your own key
- Past prices for testing, none of them copied here: NBA-Props by KyShiesty919,
  NBA-model by bviolino93, nba-odds by darcyedmiston and the props backtest by
  blip123711. Notes in nba-props by merrittocratic helped decide what to test.

For adults of legal betting age. If betting stops being fun, call or text
1-800-GAMBLER.
