"""Tests for the price feeds, the best-bets rule and the paper record."""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, run_js

from propfinder import feeds, market, paper, value
from propfinder.feeds import Quote

SETTINGS = market.load(ROOT / "market.json")
NOW = datetime(2026, 12, 22, 9, 0, tzinfo=ZoneInfo("America/New_York"))
BOOKS = ("fanduel", "draftkings", "betmgm", "betrivers", "bovada")
IDS = {"lukadoncic": 7}


def quotes_for(
    game: int, pid: int, stat: str, line: float, odd: dict[str, tuple]
) -> list[Quote]:
    """Five books agree at even prices, except the ones in `odd`."""
    quotes = []
    for book in BOOKS:
        at, over, under = odd.get(book, (line, 1.909, 1.909))
        quotes.append(Quote(game, pid, stat, at, book, over, under))
    return quotes


def outcome(name: str, point: float, price: int, **more: object) -> dict:
    """One side of a line, as the feeds send it."""
    return {
        "name": name,
        "description": "Luka Dončić",
        "point": point,
        "price": price,
    } | more


def block(key: str, outcomes: list[dict], **more: object) -> dict:
    """One book's points market."""
    market_row = {"key": "player_points", "outcomes": outcomes} | more
    return {"key": key, "markets": [market_row]}


def test_reading_both_feeds() -> None:
    """Aliases, fees, milestones and unwanted books are handled."""
    pair = [outcome("Over", 24.5, -110), outcome("Under", 24.5, -110)]
    event = {
        "bookmakers": [
            block("caesars", pair),
            block("prizepicks", pair),
            block("draftkings", pair, suspended_at="2026-12-22T01:00:00Z"),
            block("fanduel", [outcome("Yes", 30, 200)], line_type="milestone"),
            block("betmgm", [outcome("Over", 25, -110)]),
            block("prophetx", [outcome("Under", 24.5, 100)]),
            block(
                "novig", [outcome("Under", 24.5, 110, price_after_fees=105)]
            ),
        ]
    }
    found = {q.book: q for q in feeds.parse_event(event, 1, IDS)}
    assert set(found) == {"williamhill_us", "fanduel", "prophetx", "novig"}
    assert found["williamhill_us"].over == pytest.approx(1.9091, abs=1e-4)
    assert (found["fanduel"].line, found["fanduel"].over) == (29.5, 3.0)
    assert found["prophetx"].under == pytest.approx(1.98)
    assert found["novig"].under == pytest.approx(2.05)


def test_games_match_by_home_team_and_time() -> None:
    """The Clippers' two names match, and another day's game does not."""
    games = [{"id": 5, "tip": "2026-12-22T22:30:00-05:00"}]
    events = [
        {
            "id": day,
            "home_team": "Los Angeles Clippers",
            "commence_time": f"2026-12-{day}T03:30:00Z",
        }
        for day in (23, 25)
    ]
    homes = {5: "LA Clippers"}
    assert feeds.match_events(events, games, homes) == [("23", 5)]


def test_paid_credits_last_the_month() -> None:
    """Each day gets an even share of what is left."""
    first = datetime(2027, 1, 1)
    assert feeds.daily_games(500, first) == 3
    assert feeds.daily_games(20000, first) == 128
    assert feeds.daily_games(5, first) == 0
    assert feeds.daily_games(485, first, used=3) == 0


def test_paid_games_are_remembered_for_the_day(tmp_path: Path) -> None:
    """The count carries over between runs and resets overnight."""
    path = tmp_path / "meter.json"
    feeds.Meter(path, NOW).add(3)
    feeds.Meter(path, NOW).add(2)
    assert feeds.Meter(path, NOW).used == 5
    assert feeds.Meter(path, NOW + timedelta(days=1)).used == 0


def test_a_failed_feed_never_shows_the_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Errors carry a code only, and the scan carries on."""
    monkeypatch.setenv("ODDS_API_KEY", "secret-key")

    def refuse(url: str, _: object = None) -> None:
        raise urllib.error.HTTPError(url, 401, url, None, io.BytesIO())

    monkeypatch.setattr(feeds, "get_json", refuse)
    meter = feeds.Meter(tmp_path / "meter.json", NOW)
    quotes, report = feeds.fetch_odds_api([], {}, {}, meter)
    assert not quotes
    assert report.error == "error 401"
    assert "secret-key" not in str(report)


def test_a_strange_reply_does_not_stop_the_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One broken game is reported, and the rest still count."""
    monkeypatch.setenv("PROPLINE_KEY", "secret-key")
    games = [{"id": i, "tip": "2026-12-22T19:00:00-05:00"} for i in (1, 2)]
    pair = [
        outcome("Over", 24.5, -110),
        outcome("Under", 24.5, 0),
        outcome("Under", 24.5, -105),
    ]
    events = [
        {
            "id": i,
            "home_team": f"Team {name}",
            "commence_time": "2026-12-23T00:00:00Z",
        }
        for i, name in ((1, "One"), (2, "Two"))
    ]

    def reply(url: str, headers: dict) -> tuple:
        assert headers == {"X-API-Key": "secret-key"}
        assert "secret-key" not in url
        if url.endswith("/events"):
            return events, {}
        if "/events/1/" in url:
            return {"bookmakers": [None]}, {}
        return {"bookmakers": [block("fanduel", pair)]}, {
            "X-Daily-Remaining": "998"
        }

    monkeypatch.setattr(feeds, "get_json", reply)
    homes = {1: "Team One", 2: "Team Two"}
    quotes, report = feeds.fetch_propline(games, homes, IDS)
    assert [(q.game_id, q.book) for q in quotes] == [(2, "fanduel")]
    assert quotes[0].under == pytest.approx(1.952, abs=1e-3)
    assert (report.games, report.left) == (1, "998")
    assert report.error == "AttributeError"


def test_a_book_out_of_step_is_flagged() -> None:
    """Hanging a higher line at the same price makes its under a pick."""
    stale = {"betrivers": (22.5, 1.909, 1.909)}
    quotes = quotes_for(1, 7, "PTS", 20.5, stale)
    found = market.read_market(quotes, {}, {1: 10.0}, SETTINGS)
    picks = market.best_picks(quotes, found, {1: 10.0})
    assert [(p.quote.book, p.side) for p in picks] == [("betrivers", "under")]
    assert picks[0].chance > 0.55
    assert not market.best_picks(quotes, found, {1: 4.0})
    assert not market.best_picks(quotes, found, {1: 20.0})
    early = market.night_before
    assert market.best_picks(quotes, found, {1: 20.0}, "under", early)


def test_a_pick_needs_three_other_books() -> None:
    """Two books disagreeing says nothing about who is wrong."""
    quotes = quotes_for(1, 7, "PTS", 20.5, {"fanduel": (22.5, 1.9, 1.9)})[:3]
    found = market.read_market(quotes, {}, {1: 10.0}, SETTINGS)
    assert not market.best_picks(quotes, found, {1: 10.0})


def random_market(seed: int) -> tuple[list[Quote], dict[int, float]]:
    """Many players, each priced a little differently at every book."""
    rng = np.random.default_rng(seed)
    quotes, middles = [], {"PTS": 17, "REB": 6, "AST": 4, "PRA": 27}
    for pid in range(1, 41):
        for stat, mean in middles.items():
            for book in (*BOOKS, "novig"):
                line = mean + pid % 5 + float(rng.integers(-1, 2)) + 0.5
                over, under = rng.uniform(1.75, 2.1, 2)
                quotes.append(
                    Quote(1 + pid % 4, pid, stat, line, book, over, under)
                )
    return quotes, {1: 3.0, 2: 6.5, 3: 11.0, 4: 26.0}


def test_site_and_python_choose_the_same_picks() -> None:
    """The page applies exactly the rule that is graded on paper."""
    quotes, hours = random_market(4)
    found = market.read_market(quotes, {}, hours, SETTINGS)
    games = [
        {
            "id": g,
            "home": "AAA",
            "away": "BBB",
            "tip": (NOW + timedelta(hours=h)).isoformat(),
        }
        for g, h in hours.items()
    ]
    slate = value.Slate(games, {}, {}, {})
    data = value.describe(quotes, found, slate, {})
    body = (
        "return E.bestPicks(d.m,{now:d.now}).map(p=>"
        "[p.game,p.pid,p.stat,p.line,p.venue[0],p.value])"
    )
    now = NOW.timestamp() * 1000
    site = run_js(body, json.loads(json.dumps({"m": data, "now": now})))
    mine = [
        [q.game_id, q.pid, q.stat, q.line, q.book, p.value]
        for p in market.best_picks(quotes, found, hours)
        for q in (p.quote,)
    ]
    assert len(mine) > 6
    assert [row[:5] for row in site] == [row[:5] for row in mine]
    assert [row[5] for row in site] == pytest.approx(
        [row[5] for row in mine], abs=2e-3
    )


def test_stakes_stay_small() -> None:
    """Even a huge edge risks no more than one percent."""
    body = "return d.map(v=>E.stakeFor({value:v,odds:2},1000))"
    assert run_js(body, [0.5, 0.03, 0.001]) == [10, 8, 1]


def scan_day(folder: Path, hours: float, line: float) -> pd.DataFrame:
    """One scan of a game with five players, written to the record."""
    quotes = [
        q
        for pid in range(1, 6)
        for q in quotes_for(
            1, pid, "PTS", 20.5, {"betrivers": (line, 1.9, 1.9)}
        )
    ]
    found = market.read_market(quotes, {}, {1: hours}, SETTINGS)
    when = paper.Moment(NOW, {1: "2026-12-22"}, {1: hours})
    log = paper.read_log(folder / "paper.csv")
    for timing in (market.in_time, market.night_before):
        picks = market.best_picks(quotes, found, {1: hours}, "under", timing)
        log = paper.add_picks(log, picks, {1: "One"}, when)
    paper.save_scan(folder, found, when)
    log.to_csv(folder / "paper.csv", index=False)
    return log


def test_paper_record_keeps_the_first_price(tmp_path: Path) -> None:
    """Picks are written once, capped per game, and graded twice."""
    assert len(scan_day(tmp_path, 13.0, 22.5)) == market.PER_GAME
    log = scan_day(tmp_path, 8.0, 23.5)
    assert len(log) == market.PER_GAME
    assert set(log.line) == {22.5}
    scan_day(tmp_path, 1.0, 22.5)
    results = {(1, 1, "PTS"): 22.0, (1, 2, "PTS"): 23.0}
    done = paper.grade(log, tmp_path, results, {1}, SETTINGS)
    done = done.set_index("pid")
    assert done.loc[1, "profit"] == pytest.approx(0.9)
    assert done.loc[2, "profit"] == -1.0
    assert done.loc[3, "profit"] == 0.0
    assert done.loc[1, "close_value"] > 0.02
    record = paper.summary(done.reset_index(), "under")
    assert (record["bets"], record["won"], record["open"]) == (2, 1, 0)


def test_night_before_picks_are_kept_apart(tmp_path: Path) -> None:
    """They are saved, but do not count in the record on the site."""
    scan_day(tmp_path, 20.0, 22.5)
    log = scan_day(tmp_path, 8.0, 23.5)
    assert log.window.value_counts().to_dict() == {"night": 3, "morning": 3}
    assert paper.summary(log, "under")["open"] == 3


def test_a_day_is_learned_once(tmp_path: Path) -> None:
    """Finished days move the settings, and only the first time."""
    scan_day(tmp_path, 8.0, 22.5)
    scan_day(tmp_path, 1.0, 20.5)
    settings = market.load(ROOT / "market.json")
    before = settings.tax["PTS"][1]
    results = {(1, pid, "PTS"): 21.0 for pid in range(1, 6)}
    assert paper.learn(settings, tmp_path, "2026-12-22", results)
    assert settings.tax["PTS"][1] == before + 5
    assert not paper.learn(settings, tmp_path, "2026-12-22", results)
    market.save(settings, tmp_path / "market.json")
    again = market.load(tmp_path / "market.json")
    assert again.weights() == pytest.approx(settings.weights(), abs=1e-3)
