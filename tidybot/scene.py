"""Build a MuJoCo model from an object list (milestone M1).

The same builder serves random eval scenes and photo-derived digital twins.
Object dict: {"name", "category", "shape", "rgba": [r,g,b,1], "xy": [x, y], "yaw": radians}
"""
from pathlib import Path

DESK_XML = Path(__file__).resolve().parents[1] / "assets" / "desk.xml"
TABLE_Z = 0.40

# Fixed primitive per shape (sizes are MuJoCo half-sizes, meters). Twin fidelity is approximate on purpose.
SHAPES = {
    "pen":   {"type": "box",      "size": [0.05, 0.007, 0.007]},   # 10 cm pen, box so it doesn't roll
    "paper": {"type": "sphere",   "size": [0.025]},               # crumpled paper; use condim=6 + rolling friction
    "can":   {"type": "cylinder", "size": [0.025, 0.035]},        # soda can, upright
    "phone": {"type": "box",      "size": [0.04, 0.075, 0.005]},
    "box":   {"type": "box",      "size": [0.03, 0.03, 0.02]},    # fallback for unknown objects
}

CUP = {"xy": (0.38, 0.22), "inner_half": 0.065, "wall_h": 0.12}
BIN = {"xy": (0.38, -0.18), "inner_half": 0.09, "wall_h": 0.08}

DEFAULT_OBJECTS = [  # the eval set; positions filled in by random_objects()
    {"name": "blue pen", "category": "pen", "shape": "pen", "rgba": [0.1, 0.3, 0.9, 1]},
    {"name": "red pen", "category": "pen", "shape": "pen", "rgba": [0.9, 0.1, 0.1, 1]},
    {"name": "black pen", "category": "pen", "shape": "pen", "rgba": [0.08, 0.08, 0.08, 1]},
    {"name": "crumpled paper", "category": "trash", "shape": "paper", "rgba": [0.95, 0.95, 0.9, 1]},
    {"name": "paper ball", "category": "trash", "shape": "paper", "rgba": [0.9, 0.88, 0.75, 1]},
    {"name": "soda can", "category": "trash", "shape": "can", "rgba": [0.2, 0.7, 0.3, 1]},
    {"name": "phone", "category": "keep", "shape": "phone", "rgba": [0.15, 0.15, 0.2, 1]},
]


def random_objects(seed, x_range=(-0.5, 0.2), y_range=(-0.3, 0.3), min_spacing=0.09):
    """TODO (M1): copy DEFAULT_OBJECTS with random non-overlapping xy and random yaw."""
    raise NotImplementedError


def build_model(objects, cup_xy=None, bin_xy=None):
    """TODO (M1): load DESK_XML, add cup + bin (static open boxes: floor + 4 walls) and one
    <freejoint/> body per object from SHAPES, return (model, data).
    Use mujoco.MjSpec (spec = mujoco.MjSpec.from_file(...)) or XML string templating."""
    raise NotImplementedError
