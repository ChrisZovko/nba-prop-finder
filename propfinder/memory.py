"""What every player and team has done so far, with older games fading.

Fifteen seasons of box scores pass through this memory one game at a
time. Before a game it can describe every player in about 260 numbers,
all taken from earlier games, so the same code serves training on past
seasons and projecting tonight.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

from propfinder.records import (
    FACED,
    HALF_LIVES,
    NAMES,
    NEVER,
    SPOT,
    TEAM_HALF_LIVES,
    Game,
    PlayerBook,
    TeamBook,
)

RECENT, LONG = 2, 3
REGULATION = 240.0
OFFSEASON, TEAM_OFFSEASON = 0.6, 0.5
ROTATION = 6.0
LONG_ABSENCE = 4
FORGOTTEN = 40
NEW_TEAM_GAP = 15
EPOCH = pd.Timestamp("2011-01-01")

SHOTS = {"p3": 0.35, "p2": 0.52, "pf": 0.77}
SHOT_PADDING = {"p3": 60.0, "p2": 60.0, "pf": 25.0}


def _fade(half_lives: tuple[int, ...]) -> np.ndarray:
    """Weight one game loses each time another is played."""
    return 0.5 ** (1 / np.array(half_lives, float))


def feature_names() -> list[str]:
    """Name every number `Memory.describe` returns, in order."""
    names = ["w30", "gs", "career_g", "days_off", "missed", "g_team"]
    names += ["last_min", "last2_min"]
    for life in HALF_LIVES:
        names += [f"min_{life}", *(f"{s}_{life}" for s in NAMES)]
    names += [f"{s}_car" for s in NAMES]
    names += ["st_2", "st_10", "last_start", "min_sd", "career_min"]
    names += ["seas_min", "team_g", "rest", "orest", "g7", "og7", "home"]
    for life in TEAM_HALF_LIVES:
        for who in "to":
            names += [f"{who}{k}_{life}" for k in ("pace", "pts", "alw")]
    for life in TEAM_HALF_LIVES[1:]:
        names += [f"oalw_{s}_{life}" for s in NAMES]
        names += [f"tfor_{s}_{life}" for s in NAMES]
    names += [f"dpos_{s}" for s in NAMES] + [f"dall_{s}" for s in NAMES]
    kinds = ("min", "use", "ast", "reb", "3pa", "n")
    names += [f"av_{k}" for k in kinds] + [f"vac_{k}" for k in kinds]
    names += ["vacp_min", "vacp_use", "vacp_reb", "ovac_min", "ovacC_min"]
    names += ["rv_min", "rv_use", "rv_ast", "rv_reb", "pos"]
    names += ["last3", "last4", "last5", "mar_2", "mar_6", "lastmar"]
    names += ["since_ret", "abs_len", "rk_min", "rk_use", "rk_pos"]
    names += ["avp_min", "avp_n", *(f"sch_{s}" for s in FACED)]
    for life in ("12", "30", "90", "car"):
        names += [f"{shot}_{life}" for shot in SHOTS]
    return names + ["asttm", "pm_6", "pm_30", "foul_out"]


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Divide, leaving a gap where there is nothing to divide by."""
    out = np.full(np.broadcast(top, bottom).shape, np.nan)
    return np.divide(top, bottom, out=out, where=np.asarray(bottom) > 0)


class Memory:
    """Everything known before a game, updated after each one."""

    def __init__(self) -> None:
        self.players = PlayerBook()
        self.teams = TeamBook()
        self.index: dict[int, int] = {}
        self.team_index: dict[int, int] = {}
        self.rosters: dict[int, list[int]] = {}

    def spots(self, ids: np.ndarray) -> np.ndarray:
        """Row of each player, adding players never seen before."""
        return np.array(
            [self.index.setdefault(int(i), len(self.index)) for i in ids],
            dtype=int,
        )

    def team_spot(self, team: int) -> int:
        """Row of a team, adding it the first time it appears."""
        return self.team_index.setdefault(int(team), len(self.team_index))

    # Before a game ------------------------------------------------------

    def open_season(self, team: int, season: int) -> None:
        """Let last season count for less when a team starts a new one."""
        book = self.teams
        if book.season[team] == season:
            return
        for name in ("made", "allowed", "games", "pace", "points"):
            table = getattr(book, name)
            table[team] *= TEAM_OFFSEASON
        book.extra[team] *= OFFSEASON
        book.normal[team] *= OFFSEASON
        book.season[team], book.season_games[team] = season, 0
        book.absent[team], book.absent_games[team] = 0, 0
        self.rosters[team] = []

    def sign(self, who: np.ndarray, team: int, season: int) -> None:
        """Note which team each player is with this season."""
        book = self.players
        new = who[book.season[who] != season]
        for name in ("sums", "minutes", "games", "squares"):
            table = getattr(book, name)
            table[new] *= OFFSEASON
        book.ready_games[new] *= OFFSEASON
        book.ready_minutes[new] *= OFFSEASON
        book.season[new] = season
        book.season_games[new] = book.season_minutes[new] = 0
        roster = self.rosters[team]
        for spot in who[book.team[who] != team]:
            before = int(book.team[spot])
            if spot in self.rosters.get(before, []):
                self.rosters[before].remove(int(spot))
            for last in (book.last_game, book.last_ready):
                if last[spot] > NEVER:
                    last[spot] = self.teams.played[team] - NEW_TEAM_GAP
            book.team[spot], book.team_games[spot] = team, 0
        roster += [int(s) for s in who if s not in roster]

    def prepare(self, game: Game) -> tuple[np.ndarray, list[int]]:
        """Get both teams and their players ready to be described."""
        who = self.spots(game.players)
        self.players.position[who] = game.position
        pair = [self.team_spot(team) for team in game.teams]
        for side, team in enumerate(pair):
            self.open_season(team, game.season)
            self.sign(who[game.side == side], team, game.season)
        return who, pair

    def load(self, who: np.ndarray) -> np.ndarray:
        """Usual minutes, usage, assists, rebounds and threes a game.

        Games a player was available for but sat out count as zero, so
        the end of the bench does not look busier than it is.
        """
        book = self.players
        minutes = _ratio(book.ready_minutes[who], book.ready_games[who])
        base = book.minutes[who, RECENT][:, None]
        game = _ratio(book.sums[who, RECENT], base) * minutes[:, None]
        use = game[:, SPOT["FGA"]] + 0.44 * game[:, SPOT["FTA"]]
        boards = game[:, SPOT["OREB"]] + game[:, SPOT["DREB"]]
        columns = [minutes, use + game[:, SPOT["TOV"]], game[:, SPOT["AST"]]]
        columns += [boards, game[:, SPOT["FG3A"]], np.ones(len(who))]
        return np.nan_to_num(np.column_stack(columns))

    def expected(self, team: int) -> tuple[np.ndarray, np.ndarray]:
        """A team's players, and who was available for its last game."""
        roster = np.array(self.rosters[team], dtype=int)
        book = self.players
        roster = roster[book.ready_minutes[roster] > 0]
        return roster, book.last_ready[roster] == self.teams.played[team]

    def missing(self, team: int, away: np.ndarray, load: np.ndarray):
        """Regulars who are away but have been around this season."""
        roster, _ = self.expected(team)
        gap = self.teams.played[team] - self.players.last_ready[roster]
        return away & (gap < FORGOTTEN) & (load[:, 0] >= ROTATION)

    def lineup(
        self, team: int, playing: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Split a roster into who should play and who is missing."""
        roster, usual = self.expected(team)
        active = usual if playing is None else np.isin(roster, playing)
        load = self.load(roster)
        gone = self.missing(team, ~active, load)
        return {
            "who": roster[active],
            "load": load[active],
            "out": roster[gone],
            "out_load": load[gone],
        }

    def describe(
        self,
        game: Game,
        playing: tuple[np.ndarray | None, np.ndarray | None] = (None, None),
    ) -> np.ndarray:
        """Describe every player in a game, one row each.

        Args:
            game: The game; only what is known beforehand is used.
            playing: Rows of the players expected to play for each team.
                By default, those available for the team's last game.
        """
        who, pair = self.prepare(game)
        lineups = [self.lineup(t, p) for t, p in zip(pair, playing)]
        out = np.full((len(who), len(feature_names())), np.nan)
        for side in (0, 1):
            mine = game.side == side
            sides = (pair[side], pair[1 - side])
            ours = (lineups[side], lineups[1 - side])
            blocks = [
                self._history(who[mine], sides[0], game.day),
                self._calendar(who[mine], sides, game, side),
                self._opponent(who[mine], sides),
                self._absences(who[mine], sides[0], ours),
                self._form(who[mine], sides[0]),
                self._depth(who[mine], ours[0]),
                self._shooting(who[mine]),
                self._habits(who[mine], ours[0]),
            ]
            if mine.any():
                out[mine] = np.column_stack(blocks)
        return out

    def _history(self, who: np.ndarray, team: int, day: float) -> np.ndarray:
        """Games played, minutes and per-36-minute rates."""
        book = self.players
        gap = np.where(
            book.last_game[who] > NEVER,
            np.minimum(self.teams.played[team] - book.last_game[who], 30),
            30,
        )
        first = [
            book.games[who, LONG],
            book.season_games[who],
            book.career_games[who],
            np.minimum(day - book.last_day[who], 60),
            gap,
            book.team_games[who],
            np.nan_to_num(book.lately[who, 0]),
            np.nan_to_num(book.lately[who, 1]),
        ]
        rates = []
        for life in range(len(HALF_LIVES)):
            minutes = book.minutes[who, life]
            rates.append(_ratio(minutes, book.games[who, life])[:, None])
            rates.append(36 * _ratio(book.sums[who, life], minutes[:, None]))
        career = book.career_minutes[who][:, None]
        return np.column_stack(
            [*first, *rates, 36 * _ratio(book.career[who], career)]
        )

    def _calendar(
        self, who: np.ndarray, sides: tuple[int, int], game: Game, side: int
    ) -> np.ndarray:
        """Starts, steadiness of minutes, rest and home court."""
        book, team = self.players, self.teams
        weight = np.maximum(book.games[who, RECENT], 1e-6)
        mean = book.minutes[who, RECENT] / weight
        spread = np.sqrt(np.maximum(book.squares[who] / weight - mean**2, 0))
        season = np.maximum(book.season_games[who], 1)
        rest = [min(game.day - team.days[t, -1], 10.0) for t in sides]
        busy = [float((game.day - team.days[t] <= 7).sum()) for t in sides]
        shared = [team.season_games[sides[0]], *rest, *busy]
        shared.append(float(game.home == side))
        return np.column_stack(
            [
                book.starts[who],
                book.last_start[who],
                spread,
                book.career_minutes[who],
                book.season_minutes[who] / season,
                np.tile(shared, (len(who), 1)),
            ]
        )

    def _opponent(self, who: np.ndarray, sides: tuple[int, int]) -> np.ndarray:
        """Pace, scoring and what each team makes and allows."""
        team, shared = self.teams, []
        for life in range(len(TEAM_HALF_LIVES)):
            for t in sides:
                games = team.games[t, life]
                tops = (team.pace, team.points, team.allowed[:, :, 0])
                shared += [_ratio(top[t, life], games) for top in tops]
        for life in range(1, len(TEAM_HALF_LIVES)):
            for table, t in ((team.allowed, sides[1]), (team.made, sides[0])):
                rate = _ratio(table[t, life], team.pace[t, life])
                shared += list(100 * rate)
        edge = team.extra[sides[1]] / (team.normal[sides[1]] + 20)
        place = self.players.position[who].astype(int)
        return np.column_stack(
            [
                np.tile(np.array(shared, float), (len(who), 1)),
                edge[place],
                np.tile(edge[3], (len(who), 1)),
            ]
        )

    def _absences(
        self, who: np.ndarray, team: int, lineups: tuple[dict, dict]
    ) -> np.ndarray:
        """Who should be on the floor, and what missing players leave.

        Every player is described as if he plays himself.
        """
        ours, theirs = lineups
        place, mine = self.players.position, self.load(who)
        late = ~np.isin(who, ours["who"])[:, None]
        back = np.isin(who, ours["out"])[:, None]
        around = ours["load"].sum(0) + late * mine
        gone = ours["out_load"].sum(0) - back * mine
        same = place[ours["out"]][None, :] == place[who][:, None]
        same &= ours["out"][None, :] != who[:, None]
        by_place = same @ ours["out_load"][:, [0, 1, 3]]
        centers = theirs["out_load"][place[theirs["out"]] == 2, 0].sum()
        weight = max(self.teams.absent_games[team], 1e-9)
        after = [theirs["out_load"][:, 0].sum(), centers]
        after += list(self.teams.absent[team] / weight)
        return np.column_stack(
            [
                around,
                gone,
                by_place,
                np.tile(after, (len(who), 1)),
                place[who],
            ]
        )

    def _form(self, who: np.ndarray, team: int) -> np.ndarray:
        """Older single games, blowouts and time since a long absence."""
        book = self.players
        seen = book.last_game[who] > NEVER
        gap = np.where(seen, self.teams.played[team] - book.last_game[who], 0)
        away = gap >= LONG_ABSENCE
        return np.column_stack(
            [
                book.lately[who, 2:],
                book.margins[who],
                np.where(away, 0, np.minimum(book.since_return[who], 30)),
                np.minimum(np.where(away, gap, book.absence[who]), 60),
            ]
        )

    def _depth(self, who: np.ndarray, ours: dict) -> np.ndarray:
        """Where a player ranks among the teammates expected to play."""
        place = self.players.position
        mine, mates = self.load(who), ours["load"]
        other = ours["who"][None, :] != who[:, None]
        more = other & (mates[None, :, 0] > mine[:, None, 0])
        busier = other & (mates[None, :, 1] > mine[:, None, 1])
        same = other & (place[ours["who"]][None, :] == place[who][:, None])
        columns = [
            1 + more.sum(1),
            1 + busier.sum(1),
            1 + (more & same).sum(1),
        ]
        columns += [same @ mates[:, 0], same.sum(1)]
        table = np.column_stack(columns).astype(float)
        table[self.players.ready_minutes[who] <= 0] = np.nan
        return table

    def _shooting(self, who: np.ndarray) -> np.ndarray:
        """Opponents faced lately and padded shooting skill."""
        book = self.players
        faced = _ratio(book.faced[who], book.faced_games[who][:, None])
        blocks = [faced]
        totals = [book.sums[who, life] for life in (2, 3, 4)]
        for table in (*totals, book.career[who]):
            get = {name: table[:, SPOT[name]] for name in NAMES}
            tries = {
                "p3": (get["FG3M"], get["FG3A"]),
                "p2": (get["FGM"] - get["FG3M"], get["FGA"] - get["FG3A"]),
                "pf": (get["FTM"], get["FTA"]),
            }
            for shot, (made, taken) in tries.items():
                pad = SHOT_PADDING[shot]
                blocks.append((made + pad * SHOTS[shot]) / (taken + pad))
        return np.column_stack(blocks)

    def _habits(self, who: np.ndarray, ours: dict) -> np.ndarray:
        """The best passer beside a player, plus-minus and foul trouble."""
        book = self.players
        other = ours["who"][None, :] != who[:, None]
        passes = np.where(other, ours["load"][:, 2][None, :], 0)
        best = np.max(passes, axis=1, initial=0)
        best[book.minutes[who, RECENT] <= 0] = 0
        return np.column_stack(
            [best, book.plus_minus[who], book.foul_trouble[who]]
        )

    # After a game -------------------------------------------------------

    def observe(self, game: Game) -> None:
        """Learn from a finished game."""
        everyone, pair = self.prepare(game)
        on = game.minutes > 0
        who, side = everyone[on], game.side[on]
        minutes, counts = game.minutes[on], game.counts[on]
        team = np.array(pair)
        totals = np.array([counts[side == s].sum(0) for s in (0, 1)])
        clock = np.array([minutes[side == s].sum() for s in (0, 1)])
        length = np.clip(clock / REGULATION, 1, 1.6)[side]
        self._note_defence(who, team[1 - side], minutes, counts)
        self._note_player(who, team[side], game, on, length)
        self._note_ready(everyone, team, game, clock)
        self._note_totals(who, minutes, counts, length)
        for s, t in enumerate(pair):
            self._note_team(t, totals[s], totals[1 - s], clock[s], game.day)
        for t in pair:
            self._note_absences(t)

    def _note_defence(
        self,
        who: np.ndarray,
        against: np.ndarray,
        minutes: np.ndarray,
        counts: np.ndarray,
    ) -> None:
        """Compare what players did with what they usually do."""
        book, team = self.players, self.teams
        for column, name in enumerate(FACED):
            parts = ("OREB", "DREB") if name == "REB" else (name,)
            spots = [SPOT[part] for part in parts]
            top = team.extra[against, 3][:, spots].sum(1)
            low = team.normal[against, 3][:, spots].sum(1) + 20 * len(spots)
            book.faced[who, column] = (
                book.faced[who, column] * 0.94 + top / low
            )
        book.faced_games[who] = book.faced_games[who] * 0.94 + 1
        base = book.minutes[who, LONG]
        known = base > 60
        usual = _ratio(book.sums[who, LONG], base[:, None]) * minutes[:, None]
        place = book.position[who].astype(int)
        for t in np.unique(against):
            for spot, fade in ((0, 220), (1, 220), (2, 220), (3, 500)):
                rows = known & (against == t)
                rows &= (place == spot) | (spot == 3)
                keep = 0.5 ** (rows.sum() / fade)
                surplus = (counts[rows] - usual[rows]).sum(0)
                team.extra[t, spot] = team.extra[t, spot] * keep + surplus
                team.normal[t, spot] *= keep
                team.normal[t, spot] += usual[rows].sum(0)

    def _note_player(
        self,
        who: np.ndarray,
        team: np.ndarray,
        game: Game,
        on: np.ndarray,
        length: np.ndarray,
    ) -> None:
        """Update absences, starts and other habits."""
        book = self.players
        played = self.teams.played[team]
        seen = book.last_game[who] > NEVER
        gap = np.where(seen, played - book.last_game[who], 0)
        back = gap >= LONG_ABSENCE
        book.since_return[who] = np.where(back, 1, book.since_return[who] + 1)
        book.absence[who] = np.where(back, gap, book.absence[who])
        minutes, started = game.minutes[on], game.started[on]
        book.lately[who, 1:] = book.lately[who, :-1]
        book.lately[who, 0] = minutes / length
        for column, keep in enumerate((0.6, 0.88)):
            book.margins[who, column] *= keep
            book.margins[who, column] += (1 - keep) * game.margin
        book.margins[who, 2] = game.margin
        for column, keep in enumerate((0.88, 0.975)):
            book.plus_minus[who, column] *= keep
            book.plus_minus[who, column] += (1 - keep) * game.plus_minus[on]
        for column, keep in enumerate((0.6, 0.93)):
            book.starts[who, column] *= keep
            book.starts[who, column] += (1 - keep) * started
        book.last_start[who] = started
        fouls = game.counts[on][:, SPOT["PF"]] >= 5
        book.foul_trouble[who] = book.foul_trouble[who] * 0.9 + 0.1 * fouls
        book.last_day[who], book.last_game[who] = game.day, played + 1

    def _note_ready(
        self, who: np.ndarray, team: np.ndarray, game: Game, clock: np.ndarray
    ) -> None:
        """Track who was available, and the minutes each of them got."""
        book, fade = self.players, _fade(HALF_LIVES)[RECENT]
        ready = game.ready | (game.minutes > 0)
        who, side = who[ready], game.side[ready]
        length = np.clip(clock / REGULATION, 1, 1.6)[side]
        level = game.minutes[ready] / length
        book.ready_games[who] = book.ready_games[who] * fade + 1
        book.ready_minutes[who] = book.ready_minutes[who] * fade + level
        book.last_ready[who] = self.teams.played[team[side]] + 1

    def _note_totals(
        self,
        who: np.ndarray,
        minutes: np.ndarray,
        counts: np.ndarray,
        length: np.ndarray,
    ) -> None:
        """Add a game to the fading totals and the career totals."""
        book, fade = self.players, _fade(HALF_LIVES)
        level = minutes / length
        book.games[who] = book.games[who] * fade + 1
        book.minutes[who] = book.minutes[who] * fade + level[:, None]
        book.sums[who] *= fade[None, :, None]
        book.sums[who] += (counts / length[:, None])[:, None, :]
        book.squares[who] = book.squares[who] * fade[RECENT] + level**2
        book.career[who] += counts
        book.career_minutes[who] += minutes
        book.season_minutes[who] += minutes
        for name in ("career_games", "season_games", "team_games"):
            table = getattr(book, name)
            table[who] += 1

    def _note_team(
        self,
        team: int,
        made: np.ndarray,
        allowed: np.ndarray,
        clock: float,
        day: float,
    ) -> None:
        """Add a game to a team's fading totals."""
        book, fade = self.teams, _fade(TEAM_HALF_LIVES)
        size = np.clip(clock / REGULATION, 0.9, 1.3)
        trips = 0.0
        for box in (made, allowed):
            trips += box[SPOT["FGA"]] + 0.44 * box[SPOT["FTA"]]
            trips += box[SPOT["TOV"]] - box[SPOT["OREB"]]
        book.games[team] = book.games[team] * fade + size
        book.pace[team] = book.pace[team] * fade + trips / 2
        book.points[team] = book.points[team] * fade + made[SPOT["PTS"]]
        book.made[team] = book.made[team] * fade[:, None] + made
        book.allowed[team] = book.allowed[team] * fade[:, None] + allowed
        book.days[team, :-1] = book.days[team, 1:]
        book.days[team, -1] = day
        book.played[team] += 1
        book.season_games[team] += 1

    def _note_absences(self, team: int) -> None:
        """Remember how much rotation a team has lately been without."""
        roster, ready = self.expected(team)
        load, book = self.load(roster), self.teams
        gone = load[self.missing(team, ~ready, load), :4].sum(0)
        book.absent[team] = book.absent[team] * 0.87 + gone
        book.absent_games[team] = book.absent_games[team] * 0.87 + 1


def save_memory(memory: Memory, path: Path) -> None:
    """Write a memory to disk, keeping only the rows in use."""
    players, teams = len(memory.index), len(memory.team_index)
    data = {
        "ids": np.array(list(memory.index)),
        "team_ids": np.array(list(memory.team_index)),
    }
    for prefix, book, size in (
        ("p", memory.players, players),
        ("t", memory.teams, teams),
    ):
        for item in fields(book):
            values = getattr(book, item.name)[:size]
            data[f"{prefix}_{item.name}"] = values.astype(np.float32)
    np.savez_compressed(path, **data)


def load_memory(path: Path) -> Memory:
    """Read a saved memory. Rosters refill as the season is replayed."""
    memory = Memory()
    with np.load(path) as data:
        memory.index = {int(i): n for n, i in enumerate(data["ids"])}
        memory.team_index = {int(i): n for n, i in enumerate(data["team_ids"])}
        for prefix, book in (("p", memory.players), ("t", memory.teams)):
            for item in fields(book):
                values = data[f"{prefix}_{item.name}"]
                getattr(book, item.name)[: len(values)] = values
    memory.rosters = {spot: [] for spot in memory.team_index.values()}
    return memory
