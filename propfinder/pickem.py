"""PrizePicks: every pick pays the same, however wrong its line is.

A sportsbook charges more for a likelier bet. PrizePicks does not, so
the job is to find the lines furthest from our numbers. Lines come from
a public daily copy (credited in the README) and, with a PropLine key,
from its live feed. Every pick shown is written down and graded.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from propfinder.learner import Learner, log_odds
from propfinder.odds import clean_name

MIRROR = (
    "https://raw.githubusercontent.com/enkday/prizepicks-data-mirror/"
    "main/data/prizepicks-nba.json"
)
STATS = {
    "Points": "PTS",
    "Rebounds": "REB",
    "Assists": "AST",
    "3-PT Made": "FG3M",
    "FG Attempted": "FGA",
    "FG Made": "FGM",
    "3-PT Attempted": "FG3A",
    "Free Throws Attempted": "FTA",
    "Free Throws Made": "FTM",
    "Two Pointers Attempted": "FG2A",
    "Two Pointers Made": "FG2M",
    "Offensive Rebounds": "OREB",
    "Defensive Rebounds": "DREB",
    "Steals": "STL",
    "Blocked Shots": "BLK",
    "Turnovers": "TOV",
    "Personal Fouls": "PF",
}
KINDS = tuple(sorted(STATS.values()))
POWER = {2: 3.0, 3: 6.0, 4: 10.0, 5: 20.0, 6: 37.5}
FLEX = {
    3: {3: 3.0, 2: 1.0},
    4: {4: 6.0, 3: 1.5},
    5: {5: 10.0, 4: 2.0, 3: 0.4},
    6: {6: 25.0, 5: 2.0, 4: 0.4},
}
MORE, LESS = "more", "less"
GOOD = 0.555
BREAK_EVEN = 0.542
STRONGEST = 0.68
SHOWN, PER_GAME = 60, 10
SLIP = 6
FRESH_HOURS = 4
RECENT = 60
BOOTSTRAPS = 2000
COLUMNS = (
    "date",
    "seen",
    "hours",
    "game_id",
    "pid",
    "name",
    "stat",
    "line",
    "side",
    "chance",
    "raw",
    "rank",
    "actual",
    "hit",
)


@dataclass(frozen=True)
class Offer:
    """One PrizePicks line and the sides that can be picked."""

    game_id: int
    pid: int
    stat: str
    line: float
    seen: str
    sides: tuple[str, ...] = (MORE, LESS)


@dataclass(frozen=True)
class Rated:
    """An offer, our number for it and the better side.

    `raw` is the first estimate. `chance` is what the page shows.
    """

    offer: Offer
    mean: float
    score: float
    side: str
    raw: float
    chance: float


def read_mirror(
    payload: dict, ids: dict[str, int], games: dict[int, dict]
) -> list[Offer]:
    """Read the daily copy.

    Args:
        payload: The file's contents.
        ids: Player ids by simplified name.
        games: The upcoming game each player's team is in.
    """
    out = []
    for row in payload.get("props", []):
        stat = STATS.get(str(row.get("stat")))
        pid = ids.get(clean_name(str(row.get("player") or "")))
        game = games.get(pid) if pid is not None else None
        if stat is None or game is None or row.get("oddsType") != "standard":
            continue
        tip = pd.Timestamp(row["startTimeIso"])
        if abs(tip - pd.Timestamp(game["tip"])) > pd.Timedelta(hours=6):
            continue
        seen = str(row.get("providerFetchedAt") or payload["scrapedAt"])
        out.append(Offer(game["id"], pid, stat, float(row["line"]), seen))
    return out


def newest(groups: list[list[Offer]]) -> list[Offer]:
    """Keep the latest line for each player and stat."""
    best: dict[tuple, Offer] = {}
    for offer in (o for group in groups for o in group):
        key = (offer.game_id, offer.pid, offer.stat)
        old = best.get(key)
        if old is None or pd.Timestamp(offer.seen) > pd.Timestamp(old.seen):
            best[key] = offer
    return list(best.values())


def inputs(scores: np.ndarray, stats: list[str]) -> np.ndarray:
    """Columns for the learning rule, in the order of `input_names`."""
    kind = np.array([[s == k for k in KINDS] for s in stats], float)
    kind = kind.reshape(len(stats), len(KINDS))
    score = np.asarray(scores, float)[:, None]
    return np.hstack([np.ones_like(score), score, kind, kind * score])


def input_names() -> list[str]:
    """Name the rule's inputs."""
    return ["side", "score", *KINDS, *(f"score {k}" for k in KINDS)]


def rate(
    offers: list[Offer],
    chance_under: dict[tuple[int, int, str], tuple[float, float]],
    rule: Learner,
) -> list[Rated]:
    """Price every offer.

    Args:
        offers: Lines on the board.
        chance_under: For each offer's game, player and stat, our
            expected number and the raw chance of finishing below.
        rule: Turns raw chances into ones that held up in practice.
    """
    known = [o for o in offers if (o.game_id, o.pid, o.stat) in chance_under]
    if not known:
        return []
    numbers = [chance_under[(o.game_id, o.pid, o.stat)] for o in known]
    scores = log_odds(np.array([n[1] for n in numbers]))
    less = rule.chance(inputs(scores, [o.stat for o in known]))
    out = []
    for offer, (mean, _), score, p in zip(known, numbers, scores, less):
        side = LESS if p >= 0.5 else MORE
        chance = float(p if side == LESS else 1 - p)
        if side in offer.sides:
            out.append(Rated(offer, mean, float(score), side, chance, chance))
    return sorted(out, key=lambda r: (-r.chance, r.offer.pid, r.offer.stat))


def shown_inputs(raw: list[float]) -> np.ndarray:
    """Columns for the rule that corrects the chances we show.

    Claims above STRONGEST did no better than that in testing, so they
    are not taken at their word.
    """
    limited = np.minimum(np.array(raw, float), STRONGEST)
    return np.column_stack([np.ones(len(raw)), log_odds(limited)])


def choose(rated: list[Rated], shown: Learner) -> list[Rated]:
    """The picks worth showing: each player's best line.

    Picking the largest gaps also picks our largest mistakes, so `shown`
    corrects each chance by how past picks really did. If they stop
    paying, the corrected chances fall and the page empties itself.
    """
    if not rated:
        return []
    honest = shown.chance(shown_inputs([r.raw for r in rated]))
    players: set[int] = set()
    games: Counter[int] = Counter()
    out = []
    for pick, chance in zip(rated, honest):
        game, pid = pick.offer.game_id, pick.offer.pid
        if pick.raw < GOOD or chance < BREAK_EVEN:
            continue
        if pid in players or games[game] >= PER_GAME:
            continue
        players.add(pid)
        games[game] += 1
        out.append(replace(pick, chance=float(chance)))
    return out[:SHOWN]


def fresh(rated: list[Rated], now: datetime) -> list[Rated]:
    """Leave out lines seen hours ago.

    They may have moved since, so beating one proves nothing. They are
    kept off the record and out of the learning.
    """
    oldest = pd.Timestamp(now) - pd.Timedelta(hours=FRESH_HOURS)
    return [r for r in rated if pd.Timestamp(r.offer.seen) >= oldest]


def hit_counts(chances: list[float]) -> np.ndarray:
    """Chance of exactly 0, 1, 2 and so on of the picks landing."""
    spread = np.array([1.0])
    for chance in chances:
        spread = np.convolve(spread, [1 - chance, chance])
    return spread


def pays(chances: list[float]) -> dict[str, float]:
    """Average return per $1 for each way to play a slip."""
    size, spread = len(chances), hit_counts(chances)
    out = {}
    if size in POWER:
        out["power"] = POWER[size] * float(spread[-1])
    if size in FLEX:
        table = FLEX[size]
        out["flex"] = sum(pay * float(spread[n]) for n, pay in table.items())
    return out


# The record --------------------------------------------------------------


def read_log(path: Path) -> pd.DataFrame:
    """Load the picks shown so far."""
    if not path.exists():
        return pd.DataFrame(columns=list(COLUMNS))
    log = pd.read_csv(path, dtype={"date": str})
    return log.astype({"actual": float, "hit": float})


def write_down(
    log: pd.DataFrame,
    picks: list[Rated],
    dates: dict[int, str],
    hours: dict[int, float],
    names: dict[int, str],
) -> pd.DataFrame:
    """Add picks the first time they are shown. Later changes don't count."""
    seen = set(zip(log.game_id, log.pid))
    counts = Counter(log.date)
    rows = []
    for pick in picks:
        offer = pick.offer
        date = dates[offer.game_id]
        if (offer.game_id, offer.pid) in seen or counts[date] >= SHOWN:
            continue
        counts[date] += 1
        rows.append(
            {
                "date": date,
                "seen": offer.seen,
                "hours": round(hours[offer.game_id], 1),
                "game_id": offer.game_id,
                "pid": offer.pid,
                "name": names.get(offer.pid, ""),
                "stat": offer.stat,
                "line": offer.line,
                "side": pick.side,
                "chance": round(pick.chance, 4),
                "raw": round(pick.raw, 4),
                "rank": counts[date],
            }
        )
    if not rows:
        return log
    added = pd.DataFrame(rows, columns=list(COLUMNS))
    return pd.concat([log, added], ignore_index=True) if len(log) else added


def outcome(side: str, line: float, actual: float) -> float | None:
    """1 for a hit, 0 for a miss, nothing for an exact tie."""
    if actual == line:
        return None
    return float((actual > line) == (side == MORE))


def grade(
    log: pd.DataFrame,
    results: dict[tuple[int, int, str], float],
    finished: set[int],
) -> pd.DataFrame:
    """Fill in results. Players who sat out are left without a hit or miss."""
    log = log.copy()
    for i in log.index[log.actual.isna() & log.game_id.isin(finished)]:
        row = log.loc[i]
        actual = results.get((row.game_id, row.pid, row.stat))
        if actual is None:
            continue
        log.loc[i, "actual"] = actual
        log.loc[i, "hit"] = outcome(row.side, row.line, actual)
    return log


def summary(log: pd.DataFrame) -> dict:
    """The record so far, for the site."""
    done = log[log.hit.notna()]
    out: dict = {"picks": len(done), "days": int(done.date.nunique())}
    if len(done):
        games = done.groupby("game_id").hit.agg(["sum", "size"]).to_numpy()
        rng = np.random.default_rng(0)
        drawn = games[rng.integers(0, len(games), (BOOTSTRAPS, len(games)))]
        rates = drawn[..., 0].sum(1) / drawn[..., 1].sum(1)
        low, high = np.percentile(rates, [2.5, 97.5])
        out |= {
            "since": str(done.date.min()),
            "hits": int(done.hit.sum()),
            "expected": round(float(done.chance.mean()), 4),
            "range": [round(float(low), 3), round(float(high), 3)],
        }
    return out


def recent(log: pd.DataFrame) -> list[list]:
    """The newest graded picks, for the site."""
    done = log[log.hit.notna()].tail(RECENT).iloc[::-1]
    keep = ["date", "name", "stat", "side", "line", "actual", "hit"]
    return done[keep].to_numpy().tolist()


def on_day(log: pd.DataFrame, date: str) -> list[list]:
    """One day's picks, for the evening when every game has started."""
    keep = ["name", "stat", "side", "line", "actual", "hit"]
    rows = log.loc[log.date == date, keep].astype(object)
    return rows.where(rows.notna(), None).to_numpy().tolist()


def _day_file(folder: Path, date: str) -> Path:
    return folder / f"pickem_{date}.json.gz"


def keep_lines(
    folder: Path, rated: list[Rated], dates: dict[int, str]
) -> None:
    """Save every line the first time it is seen, to learn from later."""
    days: dict[str, dict[str, list]] = {}
    for item in rated:
        o = item.offer
        key = f"{o.game_id}|{o.pid}|{o.stat}"
        row = [o.line, round(item.score, 4), round(item.mean, 3), o.seen]
        days.setdefault(dates[o.game_id], {})[key] = row
    for date, rows in days.items():
        path = _day_file(folder, date)
        old = _read_day(path)
        if set(rows) - set(old):
            text = json.dumps(rows | old, separators=(",", ":"))
            path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))


def _read_day(path: Path) -> dict[str, list]:
    """Read one saved day, or nothing if there is none."""
    if not path.exists():
        return {}
    return json.loads(gzip.decompress(path.read_bytes()))


def learn(
    rule: Learner,
    folder: Path,
    date: str,
    results: dict[tuple[int, int, str], float],
) -> bool:
    """Teach the rule one finished day of lines."""
    if date in rule.days:
        return False
    scores, stats, under = [], [], []
    for key, (line, score, *_) in _read_day(_day_file(folder, date)).items():
        game, pid, stat = key.split("|")
        actual = results.get((int(game), int(pid), stat))
        hit = None if actual is None else outcome(LESS, line, actual)
        if hit is not None:
            scores.append(score)
            stats.append(stat)
            under.append(hit)
    if not scores:
        return False
    rule.learn(inputs(np.array(scores), stats), np.array(under))
    rule.days.append(date)
    return True


def learn_shown(rule: Learner, log: pd.DataFrame, date: str) -> bool:
    """Teach the correction how one finished day's picks did."""
    done = log[(log.date == date) & log.hit.notna()]
    if date in rule.days or done.empty:
        return False
    rule.learn(shown_inputs(done.raw.tolist()), done.hit.to_numpy(float))
    rule.days.append(date)
    return True


def pack(offers: list[Offer], players: list[dict], now: datetime) -> dict:
    """Shape the lines for the site, which rates them by itself.

    That way the page can also rate a line that has moved, or a newer
    copy of the board it finds on its own.

    Args:
        offers: Every line seen.
        players: One entry per player and game, from `value.pool`.
        now: When the projections were made.
    """
    spot = {(p["game"], p["pid"]): n for n, p in enumerate(players)}
    known = [o for o in offers if (o.game_id, o.pid) in spot]
    times = sorted({o.seen for o in known})
    return {
        "offers": [
            [
                spot[o.game_id, o.pid],
                KINDS.index(o.stat),
                o.line,
                [int(side in o.sides) for side in (MORE, LESS)],
                times.index(o.seen),
            ]
            for o in known
        ],
        "times": times,
        "players": players,
        "stats": KINDS,
        "labels": STATS,
        "mirror": MIRROR,
        "power": POWER,
        "flex": FLEX,
        "size": SLIP,
        "bar": [GOOD, BREAK_EVEN, STRONGEST],
        "limits": [SHOWN, PER_GAME],
        "taken": now.isoformat(timespec="minutes"),
    }
