"""Tests for the player memory, tonight's inputs and the trained models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, fake_box

from propfinder import history, memory, projector, records, tonight


def season(tmp_path: Path, box: pd.DataFrame) -> pd.DataFrame:
    """Write a fake season to disk and read it the way the app does."""
    path = tmp_path / "box.parquet"
    box.to_parquet(path)
    return history.read_season(path)


def last_game(rows: pd.DataFrame) -> tuple[memory.Memory, records.Game]:
    """Remember every game but the last, and return both."""
    games = [game for _, game in history.each_game(rows)]
    store = memory.Memory()
    for game in games[:-1]:
        store.observe(game)
    return store, games[-1]


def test_inputs_never_see_the_game_being_predicted(tmp_path: Path) -> None:
    """Changing what happened in a game must not change its inputs."""
    box = fake_box()
    changed, last = box.copy(), box.game_id == box.game_id.max()
    changed.loc[last, ["points", "assists", "fouls"]] = 40.0
    changed.loc[last & (changed.minutes > 0), "minutes"] = 20.0
    seen = []
    for number, frame in enumerate((box, changed)):
        folder = tmp_path / str(number)
        folder.mkdir()
        store, game = last_game(season(folder, frame))
        seen.append(store.describe(game))
    np.testing.assert_allclose(seen[0], seen[1])


def test_garbage_time_is_not_given_away(tmp_path: Path) -> None:
    """Healthy players count as available whether or not they got in."""
    box = fake_box()
    last = box.game_id == box.game_id.max()
    benched = last & box.reason.str.contains("COACH")
    lists = []
    for minutes in (0.0, 4.0):
        frame = box.copy()
        frame.loc[benched & (frame.athlete_id % 100 == 8), "minutes"] = minutes
        folder = tmp_path / str(minutes)
        folder.mkdir()
        rows = season(folder, frame)
        final = rows[rows.game_id == rows.game_id.max()]
        lists.append(final.athlete_id[history.available(final)].tolist())
    assert lists[0] == lists[1]


def test_memory_survives_saving(tmp_path: Path) -> None:
    """A saved memory describes the next season as the live one would."""
    first = season(tmp_path, fake_box(season=2026))
    store = memory.Memory()
    for _, game in history.each_game(first):
        store.observe(game)
    memory.save_memory(store, tmp_path / "memory.npz")
    loaded = memory.load_memory(tmp_path / "memory.npz")
    second = season(tmp_path, fake_box(8, season=2027))
    for _, game in history.each_game(second):
        np.testing.assert_allclose(
            store.describe(game), loaded.describe(game), rtol=1e-4, atol=1e-4
        )
        store.observe(game)
        loaded.observe(game)


def test_tonights_inputs_match_training_inputs(tmp_path: Path) -> None:
    """A live game is described exactly as a training game would be."""
    rows = season(tmp_path, fake_box())
    store, game = last_game(rows)
    final = rows[rows.game_id == rows.game_id.max()]
    healthy = history.available(final)
    out = set(final.athlete_id[~healthy])
    trained = pd.DataFrame(
        store.describe(game, tonight.lineups(store, game)),
        columns=memory.feature_names(),
    ).assign(pid=game.players)
    date = str(final.game_date.iloc[0])[:10]
    fixture = tonight.Fixture(int(final.game_id.iloc[0]), date, 2027, 1, 2)
    pairs = tonight.matchups(store, [fixture], out)
    live = tonight.describe(store, pairs, {})
    both = trained.set_index("pid").loc[live.pid]
    names = memory.feature_names()
    np.testing.assert_allclose(
        live[names].to_numpy(float), both[names].to_numpy(float), rtol=1e-4
    )


def test_trained_models_give_sensible_box_scores(tmp_path: Path) -> None:
    """Points should roughly equal the shots that make them up."""
    models = projector.load(ROOT / "models")
    store, game = last_game(season(tmp_path, fake_box()))
    blank = dict.fromkeys(("spread", "total"), np.nan)
    size = len(game.players)
    context = pd.DataFrame({**blank, "month": 12, "playoff": 0.0}, range(size))
    table = pd.DataFrame(store.describe(game), columns=memory.feature_names())
    got = models.project(projector.complete(table, context))
    assert (got > 0).all(axis=None) and got.MIN.between(2, 45).all()
    parts = 2 * got.FG2M + 3 * got.FG3M + got.FTM
    assert got.PTS.sum() == pytest.approx(parts.sum(), rel=0.35)
    assert list(got.PRA) == pytest.approx(list(got.PTS + got.REB + got.AST))
