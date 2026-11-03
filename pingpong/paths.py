"""Where things are. Every path in the code and in the YAML files is relative to ROOT."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
ASSETS = Path(os.environ.get("PINGPONG_ASSETS", ROOT / "assets"))  # generated; the variable is for dry-run builds
DATA = ROOT / "data"
LOGS = ROOT / "logs"

ROBOT_PARTS_YAML = CONFIGS / "hardware" / "robot_parts.yaml"
BALL_YAML = CONFIGS / "hardware" / "ball.yaml"
TABLE_YAML = CONFIGS / "hardware" / "table.yaml"
TRAINING_DIR = CONFIGS / "training"
EVAL_PRESETS_YAML = CONFIGS / "eval" / "presets.yaml"

MOTIONS = DATA / "motions" / "npz"
PLANNER_TABLES = DATA / "planner_tables"
CAPSULES = ASSETS / "capsules.json"
MJCF_DIR = ASSETS / "mjcf"
ASSET_STAMP = ASSETS / "stamp.json"
PLANNER_STAMP = PLANNER_TABLES / "stamp.json"


# the robot model, built from configs/hardware by scripts/asset/build_asset.sh (file names follow robot_parts.yaml: robot_name)
URDF_DIR = ASSETS / "urdf"
MESH_DIR = ASSETS / "meshes"
USD_DIR = ASSETS / "usd"
MJCF_NAME = "g1_29dof_paddle"
MJCF_SCENE = MJCF_DIR / f"scene_{MJCF_NAME}.xml"  # floating base
MJCF_SCENE_FIXED = MJCF_DIR / f"scene_{MJCF_NAME}_fixed.xml"

# outside this folder (override with the environment variable of the same name)
WORKSPACES = Path(os.environ.get("PINGPONG_WORKSPACES", ROOT.parents[2]))  # .../submodules/workspaces
HOLOSOMA_MODEL = Path(os.environ.get("PINGPONG_HOLOSOMA_MODEL", WORKSPACES / "humanoid_deployment/RoboJuDo/assets/robots/g1/holosoma_model"))
HOLOSOMA_ROBOT_PY = WORKSPACES / "locomotion_and_motion_tracking/holosoma/src/holosoma/holosoma/config_values/robot.py"
ROBOJUDO_G1_ENV_PY = WORKSPACES / "humanoid_deployment/RoboJuDo/robojudo/config/g1/env/g1_holosoma_env_cfg.py"


def urdf(name: str) -> Path:
    return URDF_DIR / f"{name}.urdf"


def usd(name: str) -> Path:
    return USD_DIR / name / f"{name}.usda"


def resolve(p) -> Path:
    """A path from a YAML file or the command line: absolute as it is, else relative to ROOT."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def rel(p) -> str:
    """ROOT-relative form of a path for files that are saved (so that a moved checkout still works)."""
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def find_data(p) -> Path:
    """A data file named in an older run's saved config (possibly an absolute path into another checkout): the file itself if
    it exists under ROOT, else the file of the same name in data/."""
    q = resolve(p)
    if q.exists() and q.is_relative_to(ROOT):
        return q
    for d in (MOTIONS, PLANNER_TABLES):
        if (d / q.name).exists():
            return d / q.name
    return q
