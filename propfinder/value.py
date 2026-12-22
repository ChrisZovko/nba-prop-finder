"""The value scan: PrizePicks and every sportsbook, plus the record.

Ties together the prices, our projections, the books' own numbers, the
learned rules and the block of data the website reads.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from propfinder import evidence, feeds, learner, market, odds, paper, pickem
from propfinder.evidence import Evidence
from propfinder.feeds import EXCHANGES, VENUES, Quote, Report
from propfinder.learner import Learner
from propfinder.market import Key, Middle
from propfinder.odds import Price, clean_name
from propfinder.stats import SUMS, add_up

LOG = logging.getLogger("propfinder")
AMERICAN_EVEN = 2.0
ESPN_BOOK = "draftkings"
CHART_GAMES = 20

Player = tuple[int, int]
Results = dict[Key, float]


@dataclass
class Rules:
    """Everything the scan has learned, kept in one file."""

    path: Path
    evidence: Evidence
    books: Learner
    pickem: Learner
    shown: Learner

    def save(self) -> None:
        """Write the parts that keep learning."""
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        for name in ("books", "pickem", "shown"):
            raw[name] = getattr(self, name).pack()
        self.path.write_text(json.dumps(raw), encoding="utf-8")


def load_rules(path: Path) -> Rules:
    """Read the learned rules."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    learned = [learner.unpack(raw[n]) for n in ("books", "pickem", "shown")]
    return Rules(path, evidence.load(path), *learned)


@dataclass(frozen=True)
class Slate:
    """Upcoming games, and our projection for each player in them.

    `later` holds tomorrow's games until books are likely to price them.
    """

    games: list[dict]
    dates: dict[int, str]
    homes: dict[int, str]
    means: dict[Player, dict[str, float]]
    later: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class Season:
    """This season's box scores, and which games are over."""

    box: pd.DataFrame
    finished: set[int]

    def ids(self) -> dict[str, int]:
        """Player ids by simplified name."""
        return {
            clean_name(name): int(pid)
            for pid, name in zip(self.box.pid, self.box.name)
        }

    def names(self) -> dict[int, tuple[str, str]]:
        """Each player's name and latest team."""
        last = self.box.drop_duplicates("pid", keep="last")
        return {
            int(row["pid"]): (row["name"], row["team"])
            for row in last.to_dict("records")
        }

    def results(self) -> Results:
        """Final numbers for finished games."""
        done = self.box[self.box.game_id.isin(self.finished)]
        stats = sorted({*market.CURVES, *pickem.KINDS})
        return {
            (int(row["game_id"]), int(row["pid"]), stat): float(row[stat])
            for row in done.to_dict("records")
            for stat in stats
        }


@dataclass
class Prices:
    """All the prices one refresh collected."""

    quotes: list[Quote]
    offers: list[pickem.Offer]
    reports: list[Report]


def from_espn(prices: list[Price], games: set[int]) -> list[Quote]:
    """Treat ESPN's DraftKings lines for `games` like any other book's."""

    def total(price: int | None) -> float | None:
        return feeds.decimal(price) if price else None

    return [
        Quote(
            p.game_id,
            p.pid,
            p.stat,
            p.target - 0.5,
            ESPN_BOOK,
            total(p.over),
            total(p.under),
        )
        for p in prices
        if p.stat in market.CURVES and p.game_id in games
    ]


def upcoming_game(slate: Slate, season: Season) -> dict[int, dict]:
    """The next game for every player on a team that plays."""
    by_team: dict[str, dict] = {}
    for game in slate.games:
        for team in (game["home"], game["away"]):
            by_team.setdefault(team, game)
    return {
        pid: by_team[team]
        for pid, (_, team) in season.names().items()
        if team in by_team
    }


def mirror_offers(slate: Slate, season: Season) -> list[pickem.Offer]:
    """Read the public daily copy of PrizePicks' board."""
    try:
        payload, _ = odds.get_json(pickem.MIRROR)
        games = upcoming_game(slate, season)
        return pickem.read_mirror(payload, season.ids(), games)
    except (*feeds.FEED_TROUBLE, *feeds.ODD_SHAPE) as error:
        LOG.warning("No PrizePicks copy: %s", type(error).__name__)
        return []


def collect(
    slate: Slate, season: Season, espn: list[Price], meter: feeds.Meter
) -> Prices:
    """Ask every source for prices. Only two of them need a key."""
    ids = season.ids()
    calls: list[tuple[str, Callable[[], feeds.Haul]]] = [
        (
            "PROPLINE_KEY",
            lambda: feeds.fetch_propline(slate.games, slate.homes, ids),
        ),
        (
            "ODDS_API_KEY",
            lambda: feeds.fetch_odds_api(slate.games, slate.homes, ids, meter),
        ),
    ]
    hauls = [call() for key, call in calls if os.environ.get(key)]
    for haul in hauls:
        LOG.info("%s", haul.report)
    offers = [mirror_offers(slate, season), *(h.offers for h in hauls)]
    return Prices(
        feeds.merge(
            [*(h.quotes for h in hauls), from_espn(espn, set(slate.dates))]
        ),
        pickem.newest(offers),
        [h.report for h in hauls],
    )


def american(price: float) -> int:
    """Turn total return per $1 into an American price."""
    if price >= AMERICAN_EVEN:
        return round((price - 1) * 100)
    return round(-100 / (price - 1))


def board_prices(
    espn: list[Price], quotes: list[Quote], games: set[int]
) -> list[Price]:
    """Give the main board every price a New Yorker can use, once each."""
    lines = {(p.pid, p.stat, p.target, p.book): p for p in espn}
    for q in quotes:
        if q.book in VENUES and q.game_id in games:
            key = (q.pid, q.stat, market.reach(q.line), VENUES[q.book])
            sides = [american(o) if o else None for o in (q.over, q.under)]
            old = lines.get(key)
            if old is None or old.under is None:
                lines[key] = Price(q.game_id, *key[:3], *sides, key[3])
    return list(lines.values())


def hours_away(games: list[dict], now: datetime) -> dict[int, float]:
    """Hours until each game tips off."""
    clock = pd.Timestamp(now)
    return {
        g["id"]: (pd.Timestamp(g["tip"]) - clock).total_seconds() / 3600
        for g in games
    }


def improve(
    slate: Slate, middles: dict[Key, float], rules: Rules
) -> dict[Player, dict[str, float]]:
    """Let the books' numbers move our projections."""
    books: dict[Player, dict[str, float]] = {}
    for (game, pid, stat), mean in middles.items():
        books.setdefault((game, pid), {})[stat] = mean
    out = {}
    for player, means in slate.means.items():
        moved = rules.evidence.update(means, books.get(player, {}))
        for name, parts in SUMS.items():
            if name not in rules.evidence.pull:
                moved[name] = add_up(moved, parts)
        out[player] = moved
    return out


def read_market(
    numbers: dict[Key, dict[str, float]],
    middles: dict[Key, float],
    means: dict[Player, dict[str, float]],
    rules: Rules,
) -> dict[Key, Middle]:
    """Put our number beside the books' for every stat they price."""
    out = {}
    for (game, pid, stat), median in middles.items():
        mine = means.get((game, pid))
        if mine is None:
            continue
        spread = rules.evidence.spread(stat, mine[stat], mine["MIN"])
        books = tuple(
            b for b in market.REFERENCE if b in numbers[game, pid, stat]
        )
        out[game, pid, stat] = Middle(
            game, pid, stat, median, mine[stat], spread, books
        )
    return out


def rate_offers(
    offers: list[pickem.Offer],
    means: dict[Player, dict[str, float]],
    rules: Rules,
) -> list[pickem.Rated]:
    """Work out both sides of every PrizePicks line."""
    chances = {}
    for o in offers:
        mine = means.get((o.game_id, o.pid))
        if mine:
            mean = mine[o.stat]
            over = rules.evidence.chance_over(
                o.stat, mean, mine["MIN"], o.line
            )
            chances[o.game_id, o.pid, o.stat] = (mean, 1 - over)
    return pickem.rate(offers, chances, rules.pickem)


def pool(
    slate: Slate,
    means: dict[Player, dict[str, float]],
    season: Season,
    rules: Rules,
) -> list[dict]:
    """Every player's curve for each stat, to rate any line with."""
    names, coming = season.names(), {*slate.dates}
    coming |= {game["id"] for game in slate.later}
    stats = list(pickem.KINDS)
    past = dict(tuple(season.box.groupby("pid")[stats]))
    out = []
    for (game, pid), mine in sorted(means.items()):
        if game not in coming or pid not in past:
            continue
        rows = past[pid].to_numpy(float)
        spreads = [
            rules.evidence.spread(stat, mine[stat], mine["MIN"])
            for stat in stats
        ]
        curves = zip((mine[stat] for stat in stats), spreads)
        name, team = names[pid]
        out.append(
            {
                "game": game,
                "pid": pid,
                "name": name,
                "team": team,
                "minutes": round(mine["MIN"], 1),
                "curves": [[round(m, 3), round(s, 4)] for m, s in curves],
                "average": rows.mean(axis=0).round(1).tolist(),
                "recent": rows[-CHART_GAMES:].astype(int).tolist(),
            }
        )
    return out


def catch_up(
    archive: Path, season: Season, rules: Rules
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grade both records and learn from every finished day."""
    results, box = season.results(), season.box
    bets = paper.grade(
        paper.read_log(archive / "paper.csv"),
        archive,
        results,
        season.finished,
    )
    picks = pickem.grade(
        pickem.read_log(archive / "pickem.csv"), results, season.finished
    )
    learned = False
    for date, games in box.groupby("date").game_id:
        if set(games) <= season.finished:
            learned |= paper.learn(rules.books, archive, date, results)
            learned |= pickem.learn(rules.pickem, archive, date, results)
            learned |= pickem.learn_shown(rules.shown, picks, date)
    if learned:
        rules.save()
    return bets, picks


def scan(
    slate: Slate,
    season: Season,
    espn: list[Price],
    root: Path,
    now: datetime,
) -> tuple[dict, Prices, dict[Player, dict[str, float]]]:
    """Run the whole scan.

    Returns:
        The site's data, the prices, and the improved projections.
    """
    archive, rules = root / "archive", load_rules(root / "rules.json")
    bets, picks = catch_up(archive, season, rules)
    prices = collect(
        slate, season, espn, feeds.Meter(archive / "odds_api.json", now)
    )
    numbers = market.book_numbers(prices.quotes)
    middles = market.medians(numbers)
    means = improve(slate, middles, rules)
    hours, names = hours_away(slate.games, now), season.names()
    plain = {pid: name for pid, (name, _) in names.items()}
    when = paper.Moment(now, slate.dates, hours)
    found = read_market(numbers, middles, means, rules)
    best = market.best_picks(prices.quotes, found, hours, rules.books)
    bets = paper.add_picks(bets, best, plain, when)
    paper.save_scan(archive, found, when)
    bets.to_csv(archive / "paper.csv", index=False)
    rated = rate_offers(prices.offers, means, rules)
    chosen = pickem.choose(rated, rules.shown)
    pickem.keep_lines(archive, pickem.fresh(rated, now), slate.dates)
    picks = pickem.write_down(
        picks, pickem.fresh(chosen, now), slate.dates, hours, plain
    )
    picks.to_csv(archive / "pickem.csv", index=False)
    books = describe(prices.quotes, found, slate, names, rules)
    books |= {
        "feeds": [vars(r) for r in prices.reports],
        "taken": now.isoformat(timespec="minutes"),
        "record": paper.summary(bets),
        "recent": paper.recent(bets),
    }
    players = pool(slate, means, season, rules)
    priced = {(game, pid) for game, pid, _ in numbers}
    slips = pickem.pack(prices.offers, players, now) | {
        "rule": rules.pickem.named(),
        "shown": rules.shown.named(),
        "games": [*slate.games, *slate.later],
        "picks": len(chosen),
        "checked": [list(player) for player in sorted(priced)],
        "record": pickem.summary(picks),
        "recent": pickem.recent(picks),
        "today": pickem.on_day(picks, f"{now:%Y-%m-%d}"),
    }
    return {"market": books, "pickem": slips}, prices, means


def describe(
    quotes: list[Quote],
    found: dict[Key, Middle],
    slate: Slate,
    names: dict[int, tuple[str, str]],
    rules: Rules,
) -> dict:
    """Pack prices, chances and the books' numbers tightly for the site."""
    venues, order = list(VENUES), {k: i for i, k in enumerate(found)}
    low, high = market.ODDS_RANGE
    keep = [
        q
        for q in quotes
        if q.book in VENUES
        and (q.game_id, q.pid, q.stat) in order
        and len(found[q.game_id, q.pid, q.stat].books) > market.FEWEST_OTHERS
        and any(o and low <= o <= high for o in (q.over, q.under))
    ]
    prices = []
    for q in keep:
        key = (q.game_id, q.pid, q.stat)
        chance = market.chance_at(found[key], q.line, rules.books)
        row = [order[key], venues.index(q.book), q.line]
        row += [round(o, 4) if o else None for o in (q.over, q.under)]
        prices.append([*row, round(chance, 4)])
    known = (VENUES | feeds.OFFSHORE).get
    return {
        "venues": [[k, VENUES[k], int(k in EXCHANGES)] for k in venues],
        "reference": [known(k) for k in market.REFERENCE],
        "curves": market.CURVES,
        "rules": {
            "odds": market.ODDS_RANGE,
            "value": market.MIN_VALUE,
            "others": market.FEWEST_OTHERS,
            "game": market.PER_GAME,
            "cutoff": [
                market.CUTOFF_HOURS["book"],
                market.CUTOFF_HOURS["exchange"],
            ],
        },
        "games": slate.games,
        "players": {
            str(m.pid): list(names.get(m.pid, ("", "")))
            for m in found.values()
        },
        "rows": [
            [
                m.game_id,
                m.pid,
                m.stat,
                round(m.mine, 2),
                round(m.median, 2),
                [market.REFERENCE.index(b) for b in m.books],
            ]
            for m in found.values()
        ],
        "prices": prices,
    }
