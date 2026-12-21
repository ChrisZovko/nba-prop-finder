"""Tests for feeds, scoring, and agreement between Python and the site."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from propfinder import board, boost, grade, model, odds, wide
from propfinder.features import BASE_STATS, COMBOS, STATS, build_rows

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "web" / "engine.js"
MODELS = model.load(str(ROOT / "params.json"))


def run_js(body: str, payload: object) -> object:
    """Run a snippet against the site's scoring engine."""
    script = (
        f"const E=require({json.dumps(str(ENGINE))});"
        "const d=JSON.parse(require('fs').readFileSync(0));"
        f"process.stdout.write(JSON.stringify((()=>{{{body}}})()))"
    )
    done = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)


def fake_season(days: int = 24) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two teams meeting every other day, with players sitting at random."""
    rng = np.random.default_rng(7)
    positions = ["PG", "SG", "SF", "PF", "C", "C", "SG", "SF"]
    rows, schedule = [], []
    for day in range(days):
        date = pd.Timestamp("2026-11-01") + pd.Timedelta(days=day * 2)
        schedule.append(
            {
                "game_id": day,
                "game_date": date.strftime("%Y-%m-%d"),
                "game_date_time": f"{date:%Y-%m-%d} 19:00:00-05:00",
                "home_abbreviation": "AAA",
                "away_abbreviation": "BBB",
                "status_type_completed": True,
            }
        )
        for side, team in enumerate(("AAA", "BBB")):
            for slot, pos in enumerate(positions):
                if rng.random() < 0.15:
                    continue
                row = {
                    "game_id": day,
                    "date": date,
                    "pid": side * 100 + slot + 1,
                    "name": f"{team} Player{'abcdefgh'[slot]}",
                    "pos": pos,
                    "team": team,
                    "opp": "BBB" if side == 0 else "AAA",
                    "home": 1 - side,
                    "min": float(rng.integers(14, 37)),
                    "fga": 8.0,
                }
                row |= {s: float(rng.poisson(5)) for s in BASE_STATS}
                row |= {c: sum(row[s] for s in p) for c, p in COMBOS.items()}
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(schedule)


@pytest.mark.parametrize("price,need", [(-200, 2 / 3), (150, 0.4), (100, 0.5)])
def test_break_even_rate(price: int, need: float) -> None:
    """Prices convert to the win rate they require, in both languages."""
    assert odds.implied(price) == pytest.approx(need)
    assert run_js("return E.implied(d)", price) == pytest.approx(need)


def test_curve_matches_between_python_and_site() -> None:
    """The site's chance matches the Python model for every stat."""
    cases = [
        [stat, mean, target, hits, 25]
        for stat in STATS
        for mean in (0.8, 6.0, 24.0)
        for target in (1, 5, 20)
        for hits in (0, 12, 25)
    ]
    body = (
        "return d.cases.map(([s,m,k,h,n])=>E.modelChance(d.models[s],m,k,h,n))"
    )
    models = {k: vars(v) for k, v in MODELS.items()}
    site = run_js(body, {"cases": cases, "models": models})
    for (stat, mean, target, hits, games), got in zip(cases, site):
        want = model.chance(
            MODELS[stat],
            np.array([mean]),
            target,
            np.array([hits]),
            np.array([games]),
        )[0]
        assert got == pytest.approx(want, abs=1e-6)


def test_projection_matches_between_python_and_site() -> None:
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
    data = board.build(
        games, schedule, f"{date:%Y-%m-%d}", prices, injuries, MODELS, {}
    )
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


def test_features_never_see_the_game_being_predicted() -> None:
    """Changing a day's results must not change that day's inputs."""
    games, _ = fake_season()
    last = games.date == games.date.max()
    changed = games.copy()
    changed.loc[last, "PTS"] = 99.0
    before, after = build_rows(games), build_rows(changed)
    pick = before.date == games.date.max()
    columns = ["PTS_mean", "PTS_recent", "PTS_gap", "PTS_opp", "gap_min"]
    pd.testing.assert_frame_equal(
        before.loc[pick, columns], after.loc[pick, columns]
    )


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


def test_odds_api_alternates_and_names() -> None:
    """Accents and suffixes still match, and alternates share a stat."""
    event = {
        "bookmakers": [
            {
                "title": "FanDuel",
                "markets": [
                    {
                        "key": "player_points_alternate",
                        "outcomes": [
                            {
                                "name": "Over",
                                "description": "Luka Dončić",
                                "price": -250,
                                "point": 24.5,
                            }
                        ],
                    }
                ],
            }
        ]
    }
    ids = {odds.clean_name("Luka Doncic"): 3945274}
    found = odds.parse_odds_api(event, 9, ids)
    assert found == [odds.Price(9, 3945274, "PTS", 25, -250, None, "FanDuel")]
    assert odds.clean_name("Jaime Jaquez Jr.") == "jaimejaquez"


def test_settling_bets() -> None:
    """Finished games settle legs; a player who sat is void."""
    results = {"5": {"7": [21]}}
    body = "return d.legs.map(l=>E.settle(l,d.results))"
    leg = {"game": 5, "pid": 7, "statIndex": 0, "k": 20, "side": "over"}
    legs = [leg, leg | {"side": "under"}, leg | {"pid": 8}, leg | {"game": 6}]
    got = run_js(body, {"legs": legs, "results": results})
    assert got == ["won", "lost", "void", "open"]


def test_book_wins_large_disagreements() -> None:
    """Stats stop counting when they are far from the book's number."""
    assert run_js("return E.blend(0.9,0.5,1)", None) == pytest.approx(0.5)
    assert 0.5 < run_js("return E.blend(0.6,0.5,0.35)", None) < 0.6


def test_trust_is_learned_and_has_to_be_earned() -> None:
    """A model with real signal earns weight; noise stays at the floor."""
    rng = np.random.default_rng(3)
    size = 20000
    book = rng.uniform(5, 25, size)
    lean = rng.normal(0, 2, size)
    noise = rng.normal(0, 4, size)
    frame = pd.DataFrame(
        {
            "date": "2026-12-01",
            "book": book,
            "model": book + lean,
            "spread": 3.0,
            "actual": book + 0.4 * lean + noise,
        }
    )
    assert grade.learn_trust(frame)["trust"] == pytest.approx(0.38, abs=0.04)
    useless = frame.assign(actual=book + noise)
    assert grade.learn_trust(useless)["trust"] == grade.TRUST_RANGE[0]


def test_book_mean_round_trips() -> None:
    """An even price at 18+ means the curve gives 18+ half the time."""
    mean = grade.book_mean(odds.Price(1, 1, "PTS", 18, -110, -110, "X"), 3.2)
    assert model.tail(np.array([mean]), 3.2, 18)[0] == pytest.approx(0.5)


def test_grading_uses_the_last_price_before_tip(tmp_path: Path) -> None:
    """Prices taken after tip-off are ignored."""
    games, schedule = fake_season()
    game = int(games.game_id.max())
    date = f"{games.date.max():%Y-%m-%d}"
    pid = int(games[games.game_id == game].pid.iloc[0])
    header = pd.DataFrame(columns=list(grade.COLUMNS))
    header.to_csv(tmp_path / "graded.csv", index=False)
    tip = pd.Timestamp(schedule.game_date_time.iloc[-1])
    for hours, target in ((-5, 3), (-1, 6), (1, 9)):
        price = odds.Price(game, pid, "PTS", target, -110, -110, "X")
        moment = (tip + pd.Timedelta(hours=hours)).to_pydatetime()
        grade.write_snapshot(
            tmp_path, moment, date, [price], {str(pid): {"PTS": 5.0}}
        )
    graded = grade.update(tmp_path, games, schedule, MODELS)
    assert list(graded.target) == [6]
    again = grade.update(tmp_path, games, schedule, MODELS)
    assert len(again) == 1


def test_tonights_inputs_match_training_inputs() -> None:
    """Live rows are built the same way as the rows used for training."""
    games, schedule = fake_season()
    extra = ("fg3a", "fta", "start", "pf", "pm", "scored", "conceded")
    games = games.assign(**{name: 1.0 for name in extra})
    date = games.date.max()
    trained = wide.build_wide_rows(games)
    trained = trained[trained.date == date].set_index("pid").sort_index()
    played = set(games[games.date == date].pid)
    text = f"{date:%Y-%m-%d}"
    slate = board.slate(schedule, text)
    out = set(games.pid) - played
    live = wide.tonight_rows(games, slate, text, out)
    live = live.set_index("pid").sort_index()
    names = boost.inputs(trained.reset_index())
    pd.testing.assert_frame_equal(
        trained[names], live[names], check_dtype=False
    )


def test_site_starts_from_the_trained_projection() -> None:
    """With the listed lineup the site shows the trees' own number."""
    games, schedule = fake_season()
    text = f"{games.date.max():%Y-%m-%d}"
    pid = int(games.pid.iloc[0])
    game = int(games.game_id.max())
    price = odds.Price(game, pid, "PTS", 5, -110, -110, "X")
    learned = {pid: dict.fromkeys(STATS, 7.25)}
    data = board.build(games, schedule, text, [price], [], MODELS, {}, learned)
    body = (
        "const p=d.players.find(p=>p.learned);"
        "return E.project(d,p,'PTS',[]).mean"
    )
    assert run_js(body, data) == pytest.approx(7.25)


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
    fitted = grade.match_ladders(prices, MODELS)
    assert fitted["PTS"].ladder == pytest.approx(truth, abs=0.15)
    assert fitted["REB"].ladder == MODELS["REB"].spread
