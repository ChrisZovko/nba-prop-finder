"""Tests for the PrizePicks page: lines, picks, slips and the record."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import run_js

from propfinder import feeds, pickem, value
from propfinder.learner import Learner, unpack
from propfinder.pickem import LESS, MORE, Offer, Rated

TIP = "2026-12-22T19:30:00-05:00"
GAME = {"id": 5, "home": "BOS", "away": "NY", "tip": TIP}


def plain_rule(slope: float = 1.0) -> Learner:
    """A rule that takes our number at face value."""
    names = pickem.input_names()
    weights = np.zeros(len(names))
    weights[1] = slope
    return Learner(names, weights, np.eye(len(names)) * 50)


def trusting() -> Learner:
    """A correction that changes nothing."""
    return Learner(["one", "score"], np.array([0.0, 1.0]), np.eye(2) * 50)


def rated(pid: int, chance: float, game: int = 5, side: str = LESS) -> Rated:
    """One made-up pick."""
    offer = Offer(game, pid, "PTS", 20.5, "2026-12-22T12:00:00Z")
    return Rated(offer, 18.0, 0.4, side, chance, chance)


def test_reading_the_daily_copy() -> None:
    """Only standard lines for players in an upcoming game are kept."""
    row = {
        "player": "Jaylen Brown",
        "stat": "FG Attempted",
        "line": "18.5",
        "oddsType": "standard",
        "startTimeIso": TIP,
        "providerFetchedAt": "2026-12-22T12:05:00Z",
    }
    props = [
        row,
        row | {"oddsType": "demon"},
        row | {"stat": "Dunks"},
        row | {"player": "Nobody Known"},
        row | {"startTimeIso": "2026-12-24T19:30:00-05:00"},
    ]
    got = pickem.read_mirror({"props": props}, {"jaylenbrown": 7}, {7: GAME})
    assert got == [Offer(5, 7, "FGA", 18.5, "2026-12-22T12:05:00Z")]


def test_reading_the_live_feed_keeps_open_sides() -> None:
    """A line that only allows More never becomes a Less pick."""
    base = {"description": "Jaylen Brown", "dfs_odds_type": "standard"}
    outcomes = [
        base | {"name": "Over", "point": 24.5},
        base | {"name": "Over", "point": 30.5, "dfs_odds_type": "demon"},
    ]
    block = {
        "key": "prizepicks",
        "markets": [{"key": "player_points", "outcomes": outcomes}],
    }
    got = feeds.parse_offers(
        {"bookmakers": [block]}, 5, {"jaylenbrown": 7}, "now"
    )
    assert got == [Offer(5, 7, "PTS", 24.5, "now", (MORE,))]
    under = {(5, 7, "PTS"): (20.0, 0.7)}
    assert not pickem.rate(got, under, plain_rule())
    both = [replace(got[0], sides=(LESS, MORE))]
    pick = pickem.rate(both, under, plain_rule())[0]
    assert (pick.side, round(pick.chance, 3)) == (LESS, 0.7)


def test_newest_line_wins() -> None:
    """A live line replaces the morning copy."""
    old = Offer(5, 7, "PTS", 24.5, "2026-12-22T07:05:00-05:00")
    new = Offer(5, 7, "PTS", 25.5, "2026-12-22T15:00:00Z")
    assert pickem.newest([[old], [new]]) == [new]
    assert pickem.newest([[new], [old]]) == [new]


def test_picks_are_spread_out() -> None:
    """One per player, a limit per game, and nothing too close to even."""
    picks = [rated(pid, 0.9 - pid / 100) for pid in range(12)]
    picks += [rated(3, 0.6), rated(50, 0.6, game=6), rated(51, 0.52, game=6)]
    ranked = sorted(picks, key=lambda p: -p.chance)
    pids = [p.offer.pid for p in pickem.choose(ranked, trusting())]
    assert len(pids) == len(set(pids)) == pickem.PER_GAME + 1
    assert 50 in pids and 51 not in pids


def test_picks_stop_when_they_stop_paying() -> None:
    """A bad run lowers the chances shown, then empties the page."""
    rule, day = trusting(), "2026-12-22"
    picks = [rated(pid, 0.6) for pid in range(9)]
    before = pickem.choose(picks, rule)
    log = pd.DataFrame({"date": day, "raw": [0.6] * 400, "hit": 0.0})
    log.loc[:199, "hit"] = 1.0
    assert pickem.learn_shown(rule, log, day)
    assert not pickem.learn_shown(rule, log, day)
    assert before and before[0].chance == pytest.approx(0.6)
    assert not pickem.choose(picks, rule)


def test_slip_math_matches_between_python_and_site() -> None:
    """Average returns agree, and match PrizePicks' own break-evens."""
    chances = [0.61, 0.6, 0.59, 0.58, 0.57, 0.56]
    rules = {"power": pickem.POWER, "flex": pickem.FLEX}
    body = (
        "return ['power','flex'].map(k=>"
        "E.rateSlip(d.c,E.payTable(d.r,k,d.c.length),500))"
    )
    site = run_js(body, {"c": chances, "r": rules})
    want = pickem.pays(chances)
    assert site[0]["back"] == pytest.approx(want["power"])
    assert site[1]["back"] == pytest.approx(want["flex"])
    assert 1 <= site[1]["stake"] <= 5
    assert pickem.pays([0.5466] * 6)["power"] == pytest.approx(1, abs=0.01)
    assert pickem.pays([0.5421] * 6)["flex"] == pytest.approx(1, abs=0.01)


def test_a_moved_line_is_rated_the_same_way_on_the_site() -> None:
    """Typing in a new line gives what the full scan would have said."""
    rules = value.load_rules(Path(__file__).parents[1] / "rules.json")
    site = {
        "rule": rules.pickem.named(),
        "shown": rules.shown.named(),
        "bar": [pickem.GOOD, pickem.BREAK_EVEN, pickem.STRONGEST],
    }
    cases, want = [], []
    for stat, mean, lines in (
        ("PTS", 18.0, (8.5, 14.0, 17.5, 20.5, 27.5)),
        ("AST", 4.1, (1.5, 4.0, 4.5, 7.5)),
        ("STL", 1.1, (0.5, 1.0, 2.5)),
    ):
        curve = [mean, rules.evidence.spread(stat, mean, 33.0)]
        for line in lines:
            over = rules.evidence.chance_over(stat, mean, 33.0, line)
            offer = Offer(5, 1, stat, line, "now")
            numbers = {(5, 1, stat): (mean, 1 - over)}
            both = pickem.rate([offer], numbers, rules.pickem)
            kept = pickem.choose(both, rules.shown)
            want.append((both[0].side, [round(k.chance, 3) for k in kept]))
            cases.append([{"stat": stat, "curve": curve}, line])
    body = "return d.c.map(([p,l])=>E.rateLine(d.r,p,l))"
    got = run_js(body, {"c": cases, "r": site})
    for (side, kept), reply in zip(want, got):
        assert (reply["side"], reply["keep"]) == (side, bool(kept))
        assert not kept or reply["chance"] == pytest.approx(kept[0], abs=2e-3)
    assert {bool(kept) for _, kept in want} == {True, False}


def test_slips_settle_with_ties_and_absences() -> None:
    """A sit-out drops the slip a size, and Flex pays for near misses."""
    legs = [
        {"game": 5, "pid": p, "stat": "PTS", "line": 10.5, "side": "over"}
        for p in range(6)
    ]
    slip = {
        "legs": legs,
        "kind": "flex",
        "pays": {"power": pickem.POWER, "flex": pickem.FLEX},
    }
    scored = {str(p): [20] for p in range(6)}
    boards = [
        {"5": scored},
        {"5": scored | {"0": [3]}},
        {"5": {k: v for k, v in scored.items() if k != "0"}},
        {},
    ]
    body = "return d.b.map(r=>E.settleSlip(d.s,r,['PTS']))"
    assert run_js(body, {"s": slip, "b": boards}) == [25, 2, 10, None]


def test_a_full_slip_uses_different_games_first() -> None:
    """Six games means one pick from each. Fewer games share evenly."""
    picks = [{"game": n // 3, "n": n} for n in range(18)]
    body = "return E.fillSlip(d,6).map(p=>p.game)"
    assert sorted(run_js(body, picks)) == [0, 1, 2, 3, 4, 5]
    assert sorted(run_js(body, picks[:9])) == [0, 0, 1, 1, 2, 2]


def test_the_record_keeps_the_first_line(tmp_path: Path) -> None:
    """Later scans never rewrite a pick, and ties are left out."""
    dates, hours, names = {5: "2026-12-22"}, {5: 11.0}, {1: "A", 2: "B"}
    path = tmp_path / "pickem.csv"
    log = pickem.write_down(
        pickem.read_log(path), [rated(1, 0.6)], dates, hours, names
    )
    moved = replace(rated(1, 0.66), offer=Offer(5, 1, "PTS", 30.5, "later"))
    log = pickem.write_down(log, [moved, rated(2, 0.6)], dates, hours, names)
    log.to_csv(path, index=False)
    log = pickem.read_log(path)
    assert log.line.tolist() == [20.5, 20.5]
    done = pickem.grade(log, {(5, 1, "PTS"): 12.0}, {5})
    assert done.hit.tolist()[0] == 1.0 and np.isnan(done.hit.tolist()[1])
    assert pickem.summary(done)["hits"] == 1
    today = pickem.on_day(done, "2026-12-22")
    assert [row[-1] for row in today] == [1.0, None]
    assert pickem.outcome(LESS, 20.0, 20.0) is None


def test_old_lines_stay_off_the_record() -> None:
    """A morning line first shown at night proves nothing."""
    pick = rated(1, 0.6)
    early = pd.Timestamp("2026-12-22T08:00-05:00").to_pydatetime()
    night = pd.Timestamp("2026-12-22T22:00-05:00").to_pydatetime()
    assert pickem.fresh([pick], early) == [pick]
    assert not pickem.fresh([pick], night)


def test_the_rule_learns_each_day_once(tmp_path: Path) -> None:
    """Lines that keep going under teach the rule to lean that way."""
    rule, day = plain_rule(0.0), "2026-12-22"
    items = [rated(pid, 0.5) for pid in range(200)]
    assert not pickem.choose([], trusting())
    pickem.keep_lines(tmp_path, items, {5: day})
    results = {(5, pid, "PTS"): 10.0 for pid in range(200)}
    assert pickem.learn(rule, tmp_path, day, results)
    assert not pickem.learn(rule, tmp_path, day, results)
    lean = rule.chance(pickem.inputs(np.array([0.4]), ["PTS"]))[0]
    assert lean > 0.65
    again = unpack(rule.pack())
    assert again.days == [day]
    np.testing.assert_allclose(again.weights, rule.weights, atol=1e-4)


def test_empty_boards_are_fine() -> None:
    """A day without games produces an empty page, not an error."""
    now = pd.Timestamp("2026-12-25T09:00-05:00").to_pydatetime()
    assert not pickem.rate([], {}, plain_rule())
    assert not pickem.pack([], {}, {}, now)["picks"]
    assert pickem.summary(pickem.read_log(Path("missing.csv")))["picks"] == 0
