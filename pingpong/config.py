"""Hardware configuration (configs/hardware/*.yaml) and the stamps that tie generated files to it.

A stamp is a small json next to something generated (the robot asset, the planner tables) with the hash of every config
file it was generated from. `check_stamp` fails when one of those files has changed since: the masses in
robot_parts.yaml are built into the URDF / USD / MuJoCo model, so editing the YAML alone would change nothing.
Set PINGPONG_SKIP_STAMP=1 to turn the check into a warning (e.g. while rebuilding).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path

import yaml

from . import paths


def load_yaml(path) -> dict:
    with open(paths.resolve(path)) as f:
        return yaml.safe_load(f)


@functools.lru_cache(maxsize=None)
def robot_parts() -> dict:
    return load_yaml(paths.ROBOT_PARTS_YAML)


@functools.lru_cache(maxsize=None)
def ball() -> dict:
    return load_yaml(paths.BALL_YAML)


@functools.lru_cache(maxsize=None)
def table() -> dict:
    return load_yaml(paths.TABLE_YAML)


def robot_name() -> str:
    return robot_parts()["robot_name"]


def face_x_mm() -> float:
    """Blade centre along the paddle link's x axis, from the mount [mm]."""
    r = robot_parts()
    return r["paddle_connector"]["geometry_mm"]["handle_stop_x"] + r["paddle"]["handle_length_mm"] + r["paddle"]["blade_length_mm"] / 2


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def write_stamp(stamp: Path, sources: list, **info):
    stamp.write_text(json.dumps({"sources": {paths.rel(s): sha(s) for s in sources}, **info}, indent=1) + "\n")


def check_stamp(stamp: Path, what: str, rebuild: str):
    """Raise if `what` was generated from other versions of its config files than the ones on disk."""
    problems = []
    if not stamp.exists():
        problems.append(f"no stamp at {paths.rel(stamp)}")
    else:
        for src, h in json.loads(stamp.read_text())["sources"].items():
            p = paths.resolve(src)
            if not p.exists():
                problems.append(f"{src} is missing")
            elif sha(p) != h:
                problems.append(f"{src} has changed since {what} was built")
    if not problems:
        return
    msg = f"{what} is out of date: " + "; ".join(problems) + f". Rebuild with: {rebuild}"
    if os.environ.get("PINGPONG_SKIP_STAMP") == "1":
        print(f"[WARNING] {msg} (PINGPONG_SKIP_STAMP=1: continuing)")
        return
    raise RuntimeError(msg)


def check_asset():
    check_stamp(paths.ASSET_STAMP, "the robot asset (assets/)", "scripts/asset/build_asset.sh")


def check_planner_tables():
    check_stamp(paths.PLANNER_STAMP, "the planner tables (data/planner_tables/)", "scripts/planner/build_planner_tables.sh")
