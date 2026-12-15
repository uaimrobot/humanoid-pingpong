"""Choosing each return's aim (2026-12-12): a tile of the 5 x 5 grid on the far half and / or the ball's speed off the racket.

Without a plan the planner draws every goal at random inside the aim range (runtime.AIM_RANGES) and the flight time at random in its
preferred range. A plan replaces those draws, shot by shot, cycling through its entries:

    "3,3"                   every ball to the centre tile
    "2,2; 2,4; 4,2; 4,4"    four tiles in turn
    "3,3@5.0; 3,3@6.0"      the centre tile, the ball leaving the racket at 5.0 then 6.0 m/s
    "*@5.5"                 the usual random aim, every ball at 5.5 m/s

An entry is TILE[@SPEED]. TILE = "ROW,COL" or "*" (any tile of the range at random; the usual continuous random aim when no entry
names a tile). ROW 1-5 counts from the net (1 = the row next to the net, 5 = the end line); COL 1-5 counts from the ROBOT'S RIGHT to
its left, as seen from the robot (the grid of the aim reports). Tile centres: 0.137 + 0.274 (ROW - 1) m past the net, 0.305 (COL - 3)
m to the robot's left of the centre line. SPEED: the ball's speed leaving the racket [m/s]; the planner picks the flight time that
gives it for the wanted landing (FastPlanner.speed_flight_time), within the flight times the policy was trained on (0.4-0.7 s), so a
request outside what that allows for the tile is clamped (the plan records it: ft_clamped). Trained returns: 4.2 / 5.0 / 6.0 m/s
p10 / p50 / p90 (model_31000's table).

The plan turns into the shot's aim numbers (aim_u, FastPlanner): u0, u1 = the tile's centre on the planner's 5 x 5 aim grid (the grid
is switched on only when an entry names a tile), u2, u3 drawn as before, u4 = the speed (NaN = none). With only "*" entries and no
speed the aim numbers are exactly the no-plan ones (u4 NaN), so the planner plans exactly as without a plan.

The aim range decides which tiles are allowed: "inner" (the robot's default, the inner corrections) only the inner 3 x 3 (rows and
columns 2-4); "whole" (the whole-half corrections) all 25. A tile outside the range is refused: the inner corrections were fitted on
inner goals only.
"""

from __future__ import annotations

import math
import re

import numpy as np

GRID = (5, 5)  # (deep, wide): the aim grid's tiles, 27.4 cm deep x 30.5 cm wide on a 2.74 x 1.525 m table
SPEED_LIMITS = (2.0, 10.0)  # m/s: a request outside is a typo
ALLOWED = {"inner": (range(2, 5), range(2, 5)), "whole": (range(1, 6), range(1, 6))}  # rows, columns (1-based) per aim range


def parse(text):
    """'3,3@5.0; 1,5; *@5.5' -> [{"tile": (3, 3), "speed": 5.0}, {"tile": (1, 5), "speed": None}, {"tile": None, "speed": 5.5}]."""
    if text is None or not str(text).strip():
        raise ValueError("aim plan: empty")
    entries = []
    for raw in re.split(r"[;\s]+", str(text).strip()):
        if not raw:
            continue
        tile_s, _, speed_s = raw.partition("@")
        tile_s = tile_s.strip() or "*"
        if tile_s == "*":
            tile = None
        else:
            m = re.fullmatch(r"([0-9]+),([0-9]+)", tile_s)
            if m is None:
                raise ValueError(f"aim plan entry {raw!r}: TILE[@SPEED] with TILE = ROW,COL (1-5 each) or *")
            tile = (int(m.group(1)), int(m.group(2)))
            if not (1 <= tile[0] <= GRID[0] and 1 <= tile[1] <= GRID[1]):
                raise ValueError(f"aim plan entry {raw!r}: ROW and COL are 1-{GRID[0]}")
        speed = None
        if speed_s.strip():
            try:
                speed = float(speed_s)
            except ValueError:
                raise ValueError(f"aim plan entry {raw!r}: SPEED must be a number (m/s)") from None
            if not (SPEED_LIMITS[0] <= speed <= SPEED_LIMITS[1]):
                raise ValueError(f"aim plan entry {raw!r}: speed {speed:g} m/s outside {SPEED_LIMITS[0]:g}-{SPEED_LIMITS[1]:g}")
        elif "@" in raw:
            raise ValueError(f"aim plan entry {raw!r}: a speed after @")
        entries.append({"tile": tile, "speed": speed})
    if not entries:
        raise ValueError("aim plan: no entries")
    return entries


def tile_u(row, col):
    """The aim numbers (u0, u1) of a tile's centre (fast_planner.grid_goal's inverse on the 5 x 5 grid)."""
    return (row - 0.5) / GRID[0], (col - 0.5) / GRID[1]


class AimPlan:
    """The shot-by-shot aim of a plan string (see the module doc). next(rng) gives each new ball's aim numbers, in order, cycling."""

    def __init__(self, text, aim_range="inner"):
        if aim_range not in ALLOWED:
            raise ValueError(f"aim plan: aim_range {aim_range!r}, one of {sorted(ALLOWED)}")
        self.text, self.aim_range = str(text), aim_range
        self.entries = parse(text)
        rows, cols = ALLOWED[aim_range]
        bad = [e["tile"] for e in self.entries if e["tile"] is not None and (e["tile"][0] not in rows or e["tile"][1] not in cols)]
        if bad:
            raise ValueError(f"aim plan: tile(s) {', '.join(f'{r},{c}' for r, c in bad)} outside the {aim_range} range (rows and columns "
                             f"{rows.start}-{rows.stop - 1}); the outer tiles need aim_range whole and its corrections "
                             "(data/aim_calib/aim_mlp_s5L_31000_wh.json + aim_late_s5L_31000_wh_250.json)")
        self.uses_tiles = any(e["tile"] is not None for e in self.entries)
        self.grid = GRID if self.uses_tiles else None  # the planner's aim_grid to set
        self.i = 0

    def reset(self):
        self.i = 0

    def next(self, rng):
        """The next ball's aim numbers: 5 values (u0-u3 as FastPlanner's random aim, u4 = the requested ball speed or NaN)."""
        e = self.entries[self.i % len(self.entries)]
        self.i += 1
        u = rng.uniform(0, 1, 4)  # drawn as without a plan (the same random stream), then overridden
        if e["tile"] is not None:
            u[0], u[1] = tile_u(*e["tile"])
        elif self.uses_tiles:  # "*" among named tiles: a random tile of the range
            rows, cols = ALLOWED[self.aim_range]
            u[0], u[1] = tile_u(rows[min(int(u[0] * len(rows)), len(rows) - 1)], cols[min(int(u[1] * len(cols)), len(cols) - 1)])
        return np.array([*u, math.nan if e["speed"] is None else e["speed"]])

    def describe(self):
        def one(e):
            t = "random tile" if e["tile"] is None and self.uses_tiles else "random aim" if e["tile"] is None else \
                f"row {e['tile'][0]} col {e['tile'][1]}"
            return t + ("" if e["speed"] is None else f" at {e['speed']:g} m/s")
        n = len(self.entries)
        return (f"aim plan ({self.aim_range} range, {n} entr{'y' if n == 1 else 'ies'}" + (", cycled" if n > 1 else "") + "): "
                + "; ".join(one(e) for e in self.entries)
                + " [rows from the net, columns from the robot's right]")


def aim_u_record(aim_u):
    """A shot's aim numbers for a JSON log: the 4 random-aim numbers, + the requested speed when there is one (no NaN in the file)."""
    u = [float(x) for x in aim_u]
    return u if len(u) > 4 and math.isfinite(u[4]) else u[:4]


def shot_aim(aim_u):
    """For logs: {"tile": [row, col] or None, "speed": m/s or None} of a shot's aim numbers (tile only when on a tile centre)."""
    u = [float(x) for x in aim_u]
    r, c = u[0] * GRID[0] + 0.5, u[1] * GRID[1] + 0.5
    on = abs(r - round(r)) < 1e-9 and abs(c - round(c)) < 1e-9
    sp = u[4] if len(u) > 4 and math.isfinite(u[4]) else None
    return {"tile": [int(round(r)), int(round(c))] if on else None, "speed": sp}
