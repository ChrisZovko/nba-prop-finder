"""Tests for the calls on each game: score, winner and box scores."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from conftest import ROOT, fake_box

from propfinder import games, history, memory, outlook, records, tonight

BLANK = (float("nan"), float("nan"))


def all_games(tmp_path: Path) -> list[records.Game]:
    """A fake season, read the way the app reads a real one."""
    path = tmp_path / "box.parquet"
    fake_box().to_parquet(path)
    rows = history.read_season(path)
    return [game for _, game in history.each_game(rows)]


def remember(
    played: list[records.Game],
) -> tuple[memory.Memory, games.Ratings]:
    """Replay some games."""
    store, ratings = memory.Memory(), games.Ratings()
    for game in played:
        ratings.observe(store, game)
        store.observe(game)
    return store, ratings


def test_calls_never_see_the_final_score(tmp_path: Path) -> None:
    """Changing what happened in a game must not change its inputs."""
    season = all_games(tmp_path)
    store, ratings = remember(season[:-1])
    final = season[-1]
    lineups = tonight.lineups(store, final)
    changed = replace(
        final, counts=final.counts * 3, minutes=final.minutes / 2, margin=50.0
    )
    before = games.describe(store, ratings, final, lineups)
    after = games.describe(store, ratings, changed, lineups)
    assert before is not None and after is not None
    for left, right in zip(before, after):
        np.testing.assert_allclose(left, right)
        assert np.isfinite(left).all()


def test_winning_raises_a_team(tmp_path: Path) -> None:
    """The team that keeps outscoring the other gets the better rating."""
    season = all_games(tmp_path)
    strong, weak = season[0].teams
    for game in season:
        ours = np.array(game.teams)[game.side] == strong
        game.counts[:, records.SPOT["PTS"]] *= np.where(ours, 1.3, 0.7)
    store, ratings = remember(season)
    net = (ratings.offense - ratings.defense).mean(1)
    assert net[store.team_spot(strong)] > net[store.team_spot(weak)] + 5


def test_books_lead_once_they_post() -> None:
    """With a line the call leans on it. Without one it is all ours."""
    alone = games.Call(6.0, 220.0, *BLANK)
    assert alone.best() == (6.0, 220.0) and alone.pack()["books"] is None
    mixed = games.Call(6.0, 220.0, -4.0, 230.0)
    assert mixed.best() == (pytest.approx(-3.0), pytest.approx(229.0))
    shown = mixed.pack()
    assert shown["home"] + shown["away"] == pytest.approx(229.0)
    assert shown["win"] < 0.5 < alone.pack()["win"]


def test_the_trained_rules_make_sense(tmp_path: Path) -> None:
    """Ratings survive saving, and a neutral court removes home edge."""
    caller = games.load(ROOT / "models" / "games.npz")
    games.save(caller, tmp_path / "games.npz")
    again = games.load(tmp_path / "games.npz")
    np.testing.assert_allclose(again.ratings.offense, caller.ratings.offense)
    season = all_games(tmp_path)
    store, _ = remember(season[:-1])
    lineups = tonight.lineups(store, season[-1])
    here = caller.call(store, season[-1], lineups, BLANK)
    there = again.call(store, season[-1], lineups, BLANK, neutral=True)
    assert here is not None and there is not None
    assert 0.5 < here.margin - there.margin < 5
    assert 150 < here.total < 300
    short = (lineups[0][:3], lineups[1])
    assert caller.call(store, season[-1], short, BLANK) is None


def test_box_scores_list_the_busiest_first() -> None:
    """Each team gets its own players, without the end of the bench."""
    base = dict.fromkeys(outlook.SHOWN, 1.0)
    means = {(5, p): base | {"MIN": 40.0 - 9 * p} for p in range(5)}
    names = {p: (f"Player {p}", "NY" if p % 2 else "BOS") for p in range(5)}
    game = {"id": 5, "away": "NY", "home": "BOS", "tip": "2026-12-22T19:00"}
    call = games.Call(3.0, 220.0, *BLANK)
    page = outlook.pack([game, game | {"id": 6}], {5: call}, means, names)
    assert len(page) == 1
    away, home = page[0]["box"]
    assert [row[0] for row in away] == [1, 3]
    assert [row[0] for row in home] == [0, 2]
