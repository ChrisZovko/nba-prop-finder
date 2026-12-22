"""Shape the games page: likely scores and projected box scores."""

from __future__ import annotations

from propfinder.games import Call

SHOWN = ("MIN", "PTS", "REB", "AST", "FG3M", "STL", "BLK", "TOV")
FEWEST_MINUTES = 5.0


def box_scores(
    means: dict[tuple[int, int], dict[str, float]],
    names: dict[int, tuple[str, str]],
) -> dict[tuple[int, str], list[list]]:
    """Everyone's likely line by game and team, busiest players first."""
    out: dict[tuple[int, str], list[list]] = {}
    for (game, pid), mine in means.items():
        if mine["MIN"] >= FEWEST_MINUTES and pid in names:
            name, team = names[pid]
            row = [pid, name, *(round(mine[stat], 1) for stat in SHOWN)]
            out.setdefault((game, team), []).append(row)
    first_stat = 2
    return {
        key: sorted(rows, key=lambda row: -row[first_stat])
        for key, rows in out.items()
    }


def pack(
    games: list[dict],
    calls: dict[int, Call | None],
    means: dict[tuple[int, int], dict[str, float]],
    names: dict[int, tuple[str, str]],
) -> list[dict]:
    """One entry for every game we could call, in tip-off order."""
    boxes = box_scores(means, names)
    out = []
    for game in games:
        call = calls.get(game["id"])
        if call is not None:
            sides = [game["away"], game["home"]]
            box = [boxes.get((game["id"], team), []) for team in sides]
            out.append(game | {"call": call.pack(), "box": box})
    return out
