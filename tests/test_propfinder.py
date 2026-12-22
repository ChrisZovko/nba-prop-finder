"""Tests for the board, the shared math, and Python against the site."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import MODELS, fake_season, run_js

from propfinder import board, ladders, model, odds
from propfinder.features import STATS, build_rows

EMPTY = pd.DataFrame(columns=["game_id", "pid", "date", *board.RESULT_STATS])


@pytest.mark.parametrize("price,need", [(-200, 2 / 3), (150, 0.4), (100, 0.5)])
def test_break_even_rate(price: int, need: float) -> None:
    """Prices convert to the win rate they require, in both languages."""
    assert odds.implied(price) == pytest.approx(need)
    assert run_js("return E.implied(d)", price) == pytest.approx(need)


def test_curve_matches_between_python_and_site() -> None:
    """The site's curve matches Python's for tight and wide spreads."""
    cases = [
        [mean, spread, target]
        for mean in (0.8, 6.0, 24.0)
        for spread in (1.0, 1.2, 3.3)
        for target in (1, 5, 20)
    ]
    site = run_js("return d.map(c=>E.tail(...c))", cases)
    for (mean, spread, target), got in zip(cases, site):
        want = model.tail(np.array([mean]), spread, target)[0]
        assert got == pytest.approx(want, abs=1e-6)


def test_what_if_matches_between_python_and_site() -> None:
    """Replaying a day and building its board give the same projection."""
    games, schedule = fake_season()
    date = games.date.max()
    rows = build_rows(games)
    rows = model.with_minutes(rows[rows.date == date], MODELS["MIN"])
    played = set(games[games.date == date].pid)
    names = games.drop_duplicates("pid").set_index("pid").name
    injuries = [
        {"name": n, "status": "Out"}
        for p, n in names.items()
        if p not in played
    ]
    prices = [
        odds.Price(int(games.game_id.max()), int(p), "PTS", 5, -110, -110, "X")
        for p in rows.pid
    ]
    text = f"{date:%Y-%m-%d}"
    season = board.Season(games, schedule, EMPTY)
    data = board.build(season, text, prices, injuries, MODELS, {}, {})
    body = (
        "const out=p=>p.status==='Out';"
        "return d.players.filter(p=>!out(p)).map(p=>[p.id,d.stats.map(s=>"
        "E.project(d,p,s,d.players.filter(m=>m.team===p.team&&out(m))).mean)])"
    )
    site = dict(run_js(body, data))
    assert len(site) == len(rows) > 8
    for i, stat in enumerate(STATS):
        want = model.expected(MODELS[stat], rows, stat)
        got = [site[pid][i] for pid in rows.pid]
        assert got == pytest.approx(list(want), abs=0.02)


def test_site_starts_from_the_trained_projection() -> None:
    """With the listed lineup the site shows the trained models' number."""
    games, schedule = fake_season()
    text = f"{games.date.max():%Y-%m-%d}"
    pid = int(games.pid.iloc[0])
    game = int(games.game_id.max())
    price = odds.Price(game, pid, "PTS", 5, -110, -110, "X")
    learned = {pid: {s: [7.25, 2.0] for s in STATS}}
    season = board.Season(games, schedule, EMPTY)
    data = board.build(season, text, [price], [], MODELS, {}, learned)
    body = (
        "const p=d.players.find(p=>p.learned);"
        "return E.project(d,p,'PTS',[]).mean"
    )
    assert run_js(body, data) == pytest.approx(7.25)


def espn_item(name: str, target: float, price: str, pid: int = 7) -> dict:
    """Build one item shaped like ESPN's feed."""
    return {
        "type": {"name": name},
        "athlete": {"$ref": f"http://x/athletes/{pid}?lang=en"},
        "odds": {"american": {"value": price}},
        "current": {"target": {"value": target}},
    }


def test_espn_pairs_and_alternates() -> None:
    """Two prices make a main line; milestones stand alone."""
    items = [
        espn_item("Total Points", 17.5, "-114"),
        espn_item("Total Points", 17.5, "-111"),
        espn_item("Points Milestones", 20, "+160"),
        espn_item("1st Half Total", 110.5, "-110"),
        espn_item("Total Points and Assists", 24.5, "-120"),
        espn_item("Total Points and Assists", 24.5, "EVEN"),
        espn_item("Total Rebounds", 3.5, "-160"),
        espn_item("Total Rebounds", 11.5, "-105"),
    ]
    found = odds.parse_espn(items, 1)
    assert [(p.stat, p.target, p.over, p.under) for p in found] == [
        ("PTS", 18, -114, -111),
        ("PTS", 20, 160, None),
        ("PA", 25, -120, 100),
    ]


def test_names_match_across_feeds() -> None:
    """Accents and suffixes do not get in the way."""
    assert odds.clean_name("Luka Dončić") == odds.clean_name("Luka Doncic")
    assert odds.clean_name("Jaime Jaquez Jr.") == "jaimejaquez"


def test_settling_bets() -> None:
    """Finished games settle legs. Sitting out or an exact tie is void."""
    results = {"5": {"7": [3, 21]}}
    body = "return d.legs.map(l=>E.settle(l,d.results,['REB','PTS']))"
    leg = {"game": 5, "pid": 7, "stat": "PTS", "k": 20, "side": "over"}
    tie = {"game": 5, "pid": 7, "stat": "PTS", "line": 21, "side": "under"}
    legs = [leg, leg | {"side": "under"}, leg | {"pid": 8}, leg | {"game": 6}]
    legs += [tie, tie | {"line": 21.5}, tie | {"line": 20}]
    got = run_js(body, {"legs": legs, "results": results})
    assert got == ["won", "lost", "void", "open", "void", "won", "lost"]


def test_results_cover_every_tracked_stat() -> None:
    """Slips can settle on shots and fouls as well as points."""
    schedule = pd.DataFrame({"status_type_completed": [True], "game_id": [4]})
    row = {s: n for n, s in enumerate(board.RESULT_STATS)}
    row |= {"game_id": 4, "pid": 9, "date": "2026-12-20"}
    games, _ = fake_season(2)
    schedule["game_date"] = "2026-12-20"
    season = board.Season(games, schedule, pd.DataFrame([row]))
    data = board.build(season, "2026-12-21", [], [], MODELS, {}, {})
    assert data["results"]["4"]["9"] == list(range(len(board.RESULT_STATS)))
    assert {"PF", "FGA", "PTS", "PRA"} <= set(data["resultStats"])


def test_book_mean_round_trips() -> None:
    """An even price at 18+ means the curve gives 18+ half the time."""
    price = odds.Price(1, 1, "PTS", 18, -110, -110, "X")
    mean = ladders.book_mean(price, 3.2)
    assert model.tail(np.array([mean]), 3.2, 18)[0] == pytest.approx(0.5)


def test_curve_is_learned_from_the_books_ladder() -> None:
    """With an even cut the fitted spread returns to the true one."""
    truth, cut = 2.4, 0.02
    prices = []
    for pid in range(12):
        mean = 12.0 + pid
        for target in range(6, 40, 2):
            chance = float(model.tail(np.array([mean]), truth, target)[0])
            if not 0.04 < chance < 0.94:
                continue
            need = chance + cut
            price = round(100 / need - 100)
            if need > 0.5:
                price = -round(100 * need / (1 - need))
            prices.append(odds.Price(1, pid, "PTS", target, price, None, "X"))
        middle = int(mean)
        fair = float(model.tail(np.array([mean]), truth, middle)[0])
        sides = [
            -round(100 * q / (1 - q)) if q > 0.5 else round(100 / q - 100)
            for q in (fair, 1 - fair)
        ]
        prices.append(odds.Price(1, pid, "PTS", middle, *sides, "X"))
    fitted = ladders.match_ladders(prices, MODELS)
    assert fitted["PTS"].ladder == pytest.approx(truth, abs=0.15)
    assert fitted["REB"].ladder == MODELS["REB"].spread
