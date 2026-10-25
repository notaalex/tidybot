"""Sim frame constants and the digital-twin builder (sim spec -> MuJoCo model).

The same builder serves photo-derived twins (a `sim_spec.json` from the web page) and random eval
scenes (`spec_from_objects`). This module imports only the standard library at import time, so the
web server can import the constants without loading MuJoCo.

Object dict (sim spec, see prompts/web-demo.md section 8):
  {"id", "body_name", "name", "shape", "rgba", "xy", "yaw", "size_m": [l, w, h], "sim_hints", ...}
"""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESK_XML = ROOT / "assets" / "desk.xml"  # legacy floating-gripper scene, still used by scripts/test_vision.py
DROIDS_DIR = ROOT / "assets" / "droids"   # Triton Droids onboarding scene: Panda arm + wood table (load by absolute path)
SCENE_XML = DROIDS_DIR / "tidybot_scene.xml"  # twin base: onboarding look + overhead camera, no bin or cube
TIMESTEP = 0.002  # physics step (s); 2 ms keeps the welds and liquid balls stable at half the cost of 1 ms

# Sim frame (droids scene). Meters, z up. As seen from the overhead camera: image right = +x, image up = +y.
TABLE = {"half": (0.8, 0.575), "top_z": 0.76}  # simpleWoodTable top surface, centered at the origin
TABLE_Z = TABLE["top_z"]
ARM_BASE_XY = (-0.5, 0.0)  # Panda base, on the table's -x side

# The photographed desk maps onto this rectangle: the part of the table the Panda reaches top-down
# (IK sweep with the onboarding planner at 2 cm and 32 cm above the table). The sim owns these values;
# everything else imports them, never copies them.
WORKSPACE = {"x": (-0.20, 0.25), "y": (-0.25, 0.25)}

# Primitive per shape. "size" is MuJoCo half-sizes in meters at real-world scale, before crowding.
# Box-like shapes take their length/width from the spec's size_m when it has one.
SHAPES = {
    "pen":        {"type": "box",      "size": [0.05, 0.007, 0.007]},   # 10 cm pen, box so it doesn't roll
    "paper":      {"type": "ellipsoid", "size": [0.03, 0.025, 0.018]},  # crumpled paper or wrapper
    "can":        {"type": "cylinder", "size": [0.033, 0.06]},          # soda can, upright (radius, half height)
    "phone":      {"type": "box",      "size": [0.04, 0.075, 0.005]},
    "box":        {"type": "box",      "size": [0.03, 0.03, 0.02]},     # fallback; uses size_m when given
    "cup_liquid": {"type": "cup",      "size": [0.024, 0.025]},         # open cup with liquid balls (outer radius, half height)
    "glasses":    {"type": "glasses",  "size": [0.07, 0.024, 0.012]},   # eyeglasses: half frame width, half lens height, half thickness
}

# Default containers: open boxes (floor + 4 walls) in the reachable strips beside the arm, outside
# WORKSPACE. inner_half = inner half-width, wall_h = wall height above the table.
CUP = {"xy": (-0.25, 0.40), "inner_half": 0.065, "wall_h": 0.12}
BIN = {"xy": (-0.20, -0.40), "inner_half": 0.10, "wall_h": 0.08}
TRAY = {"xy": (0.00, 0.40), "inner_half": 0.10, "wall_h": 0.02}
CONTAINERS = {"cup": CUP, "bin": BIN, "tray": TRAY}
CONTAINER_RGBA = {"cup": [0.25, 0.27, 0.32, 1], "bin": [0.18, 0.42, 0.26, 1], "tray": [0.92, 0.93, 0.95, 1]}
WALL_T = 0.008  # container wall and floor thickness

# Liquid: small spheres inside a cup_liquid object.
BALL_R = 0.006
BALL_RGBA = [0.15, 0.45, 0.95, 1]
BALL_FRICTION = 0.08  # low: the balls slide past each other like a liquid
CUP_WALL_T = 0.003
CUP_FLOOR_T = 0.004
# Ball-filled cups keep a fixed size (balls don't scale): inner radius, inner height. Seven balls fit
# per layer, so a full cup (20 balls) fills to about 1 cm below the rim.
CUP_DESIGNS = {"cup": (0.021, 0.046), "bottle": (0.020, 0.120)}

FLAT_WORDS = ("sticker", "card", "sheet", "note", "napkin", "receipt")  # name hints for very flat objects
BAG_WORDS = ("bag", "wrapper", "packet", "pouch")

MIN_SCALE = 0.5         # crowding never shrinks primitives below half size
MAX_GRASP_W = 0.065     # the Panda hand opens 8 cm; keep pickable objects narrower than this across the grasp
MAX_PICK_L = 0.16       # and short enough to fit the bin
GAP = 0.015             # nudged objects end up at least this far apart (room for the fingers)
SPREAD_GAPS = ()  # first try to spread the twin this far apart (room to set things down beside)
TABLE_MARGIN = 0.03
EDGE_MARGIN_M = 0.10    # placed objects stay at least this far from every table edge (fall risk)
PLACE_GAP_M = 0.018     # gap between a placed object and the object it is placed next to

DEFAULT_OBJECTS = [  # the eval set; positions filled in by random_objects()
    {"name": "blue pen", "category": "pen", "shape": "pen", "rgba": [0.1, 0.3, 0.9, 1]},
    {"name": "red pen", "category": "pen", "shape": "pen", "rgba": [0.9, 0.1, 0.1, 1]},
    {"name": "black pen", "category": "pen", "shape": "pen", "rgba": [0.08, 0.08, 0.08, 1]},
    {"name": "crumpled paper", "category": "trash", "shape": "paper", "rgba": [0.95, 0.95, 0.9, 1]},
    {"name": "paper ball", "category": "trash", "shape": "paper", "rgba": [0.9, 0.88, 0.75, 1]},
    {"name": "soda can", "category": "trash", "shape": "can", "rgba": [0.2, 0.7, 0.3, 1]},
    {"name": "phone", "category": "keep", "shape": "phone", "rgba": [0.15, 0.15, 0.2, 1]},
]


# ---------------------------------------------------------------- spec helpers
def random_objects(seed, x_range=WORKSPACE["x"], y_range=WORKSPACE["y"], min_spacing=0.09):
    """DEFAULT_OBJECTS with random non-overlapping xy (inside WORKSPACE by default) and random yaw."""
    import random

    rng = random.Random(seed)
    out = []
    for o in DEFAULT_OBJECTS:
        for _ in range(500):
            xy = [rng.uniform(x_range[0] + 0.04, x_range[1] - 0.04), rng.uniform(y_range[0] + 0.04, y_range[1] - 0.04)]
            if all(math.dist(xy, p["xy"]) >= min_spacing for p in out):
                break
        out.append({**o, "xy": xy, "yaw": rng.uniform(-math.pi, math.pi)})
    return out


def spec_from_objects(objects, moves=None):
    """Wrap a plain object list into a minimal sim spec. moves: {name: container} to pick and place."""
    moves = moves or {}
    objs, steps = [], []
    for i, o in enumerate(objects, 1):
        objs.append({"id": i, "body_name": f"obj_{i}", "sim_hints": {}, **o})
        if o["name"] in moves:
            steps.append({"order": len(steps) + 1, "object_id": i, "body_name": f"obj_{i}", "pick": o["name"],
                          "place": moves[o["name"]], "handling": dict(HANDLING_NORMAL)})
    return {"version": 1, "objects": objs, "steps": steps,
            "containers": {k: {**v, "source": "default"} for k, v in CONTAINERS.items()}}


HANDLING_NORMAL = {"approach": "top", "yaw_deg": 0, "speed": "normal", "keep_upright": False, "grip": "normal",
                   "release_height_cm": 2}


def containers_from_spec(spec):
    """{name: {"xy", "inner_half", "wall_h"}} for cup, bin, tray (defaults fill any gap)."""
    out = {}
    given = spec.get("containers") or {}
    for name, default in CONTAINERS.items():
        c = given.get(name) or {}
        if c.get("source") == "default":  # a default placed by an older frame: today's default spot
            c = {}
        out[name] = {"xy": tuple(float(v) for v in (c.get("xy") or default["xy"])),
                     "inner_half": float(c.get("inner_half") or default["inner_half"]),
                     "wall_h": float(c.get("wall_h") or default["wall_h"])}
    return out


def _spec_ws(spec):
    """The WORKSPACE the spec's xy were mapped onto (frame.workspace), else today's."""
    ws = (spec.get("frame") or {}).get("workspace") or {}
    try:
        return {"x": tuple(float(v) for v in ws["x"]), "y": tuple(float(v) for v in ws["y"])}
    except (KeyError, TypeError, ValueError):
        return {"x": tuple(WORKSPACE["x"]), "y": tuple(WORKSPACE["y"])}


def remap_xy(xy, src_ws):
    """A point mapped onto an older workspace rectangle -> the same desk point on today's WORKSPACE."""
    out = []
    for a, v in zip("xy", xy[:2]):
        (s0, s1), (d0, d1) = src_ws[a], WORKSPACE[a]
        out.append(d0 + (float(v) - s0) * (d1 - d0) / ((s1 - s0) or 1.0))
    return out


def _size_in_ws_m(spec):
    """True for specs from before round 2, whose size_m was the photo footprint in workspace meters (their
    frame.scale was sim meters per real meter, < 1). Newer specs give size_m in real meters."""
    sc = (spec.get("frame") or {}).get("scale") or {}
    try:
        return float(sc.get("x")) < 1.0
    except (TypeError, ValueError):
        return False


def _desk_scale(spec):
    """(kx, ky): the spec's workspace meters -> real meters, from frame.desk_size_m; None when unknown."""
    frame = spec.get("frame") or {}
    desk = frame.get("desk_size_m")
    if not desk or len(desk) != 2 or not all(desk):
        return None
    ws = _spec_ws(spec)
    ws_w = ws["x"][1] - ws["x"][0]
    ws_d = ws["y"][1] - ws["y"][0]
    return float(desk[0]) / ws_w, float(desk[1]) / ws_d


def _is_bottle(obj):
    return "bottle" in str(obj.get("name", "")).lower()


# ---------------------------------------------------------------- layout: sizes, crowding, nudging
def plan_layout(spec):
    """Decide each object's primitive, size, and position in the twin. Pure Python, no MuJoCo.

    Real desks are much bigger than WORKSPACE, so a twin keeps the mapped positions but shrinks every
    primitive by one crowding scale (MIN_SCALE..1) until the objects can be nudged apart. Pickable
    objects are also capped at MAX_GRASP_W across the grasp axis. Returns a dict:
      {"objects": [plan...], "scale": s, "containers": {...}, "warnings": [...]}
    """
    containers = containers_from_spec(spec)
    k = _desk_scale(spec) if _size_in_ws_m(spec) else None
    src_ws = _spec_ws(spec)
    movable = {s.get("body_name") or f"obj_{s.get('object_id')}" for s in spec.get("steps", [])}
    warnings = []
    base = []
    for o in spec.get("objects", []):
        shape = o.get("shape") if o.get("shape") in SHAPES else "box"
        if shape != o.get("shape"):
            warnings.append(f"{o.get('name')}: unknown shape {o.get('shape')!r}, using box")
        body = o.get("body_name") or f"obj_{o['id']}"
        yaw = float(o.get("yaw") or 0.0)
        p = {"id": o.get("id"), "body_name": body, "name": o.get("name", body), "shape": shape,
             "rgba": list(o.get("rgba") or [0.6, 0.6, 0.6, 1]), "yaw": yaw,
             "xy0": remap_xy(o["xy"], src_ws), "movable": body in movable,
             "sim_hints": dict(o.get("sim_hints") or {}), "attributes": dict(o.get("attributes") or {})}
        p["rgba"] = [float(c) for c in (p["rgba"] + [1])[:4]]
        p["rgba"][3] = 1.0
        st = SHAPES[shape]
        name_l = str(o.get("name", "")).lower()
        # flat wrappers and bags are thin boxes (they lie flat, and a box carries the photo texture)
        kind = "box" if shape == "paper" and any(w in name_l for w in BAG_WORDS) else st["type"]
        if shape == "cup_liquid":
            r_in, h_in = CUP_DESIGNS["bottle" if _is_bottle(o) else "cup"]
            r_out = r_in + CUP_WALL_T
            p.update(kind="cup", r_in=r_in, h_in=h_in, dims=[2 * r_out, 2 * r_out, h_in + CUP_FLOOR_T], fixed_size=True)
            fill = {"full": 1.0, "partial": 0.5, "none": 0.0}.get(p["attributes"].get("liquid"), None)
            n = p["sim_hints"].get("liquid_balls")
            if n is None:
                n = round(20 * (p["sim_hints"].get("liquid_fill", fill if fill is not None else 0.5)))
            p["n_balls"] = int(max(0, min(30, n)))
        else:
            dims = [2 * v for v in st["size"]]
            if st["type"] == "cylinder":
                dims = [dims[0], dims[0], dims[1]]
            size_m = o.get("size_m")
            # Known-size things (pens, phones, cans, glasses) keep their real size; boxes and paper take
            # the photo footprint, which varies a lot (a chip bag vs a sticker vs a laptop corner).
            if size_m and shape in ("box", "paper") and len(size_m) >= 2:
                l, w = float(size_m[0]), float(size_m[1])
                if k:  # footprint sizes are in workspace meters: undo the photo -> workspace squeeze
                    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
                    l = l * math.hypot(c * k[0], s * k[1])
                    w = w * math.hypot(s * k[0], c * k[1])
                h = float(size_m[2]) if len(size_m) > 2 and size_m[2] else dims[2]
                dims = [min(max(l, 0.01), 0.6), min(max(w, 0.01), 0.6), min(max(h, 0.002), 0.3)]
            name = str(o.get("name", "")).lower()
            if any(w in name for w in FLAT_WORDS):
                dims[2] = min(dims[2], 0.003)
            elif any(w in name for w in BAG_WORDS):
                dims[2] = min(dims[2], 0.03)
            if shape == "can":
                dims[0] = dims[1] = min(dims[0], dims[1])
            if shape == "paper":
                dims[2] = min(dims[2], 0.6 * min(dims[0], dims[1]))
            p.update(kind=kind, dims=dims, fixed_size=False)
        base.append(p)

    # Crowding: the largest scale in [MIN_SCALE, 1] at which nudging separates everything.
    ws_area = (WORKSPACE["x"][1] - WORKSPACE["x"][0]) * (WORKSPACE["y"][1] - WORKSPACE["y"][0])
    area = sum(p["dims"][0] * p["dims"][1] for p in base if not p["fixed_size"]) or 1e-9
    fixed_area = sum(p["dims"][0] * p["dims"][1] for p in base if p["fixed_size"])
    s0 = math.sqrt(max(0.05, 0.40 * ws_area - fixed_area) / area)
    scale = min(1.0, max(MIN_SCALE, s0))
    while True:
        plans = None
        for g in SPREAD_GAPS:  # a spread-out twin leaves room beside every object for table placements
            trial = [_scaled(p, scale) for p in base]
            if _nudge(trial, containers, iters=600, gap=g):
                plans, ok = trial, True
                break
        if plans is None:
            plans = [_scaled(p, scale) for p in base]
            ok = _nudge(plans, containers)
        if ok or scale <= MIN_SCALE + 1e-9:
            break
        scale = max(MIN_SCALE, scale - 0.05)
    if not ok:
        warnings.append("desk too crowded: some objects still touch after nudging")
    for p in plans:
        p["nudged_m"] = round(math.dist(p["xy"], p["xy0"]), 3)
    return {"objects": plans, "scale": round(scale, 3), "containers": containers, "warnings": warnings}


def _scaled(p, scale):
    q = {**p, "dims": list(p["dims"]), "xy": list(p["xy0"]), "yaw": p["yaw"]}
    if not p["fixed_size"]:
        q["dims"] = [p["dims"][0] * scale, p["dims"][1] * scale, max(0.002, p["dims"][2] * scale)]
        if q["kind"] == "glasses":
            q["dims"][2] = max(q["dims"][2], 0.012)
    if q["movable"] and q["kind"] not in ("cup",):
        l, w = q["dims"][0], q["dims"][1]
        if w > l:  # keep length along yaw as the long side, so the gripper closes across the short one
            q["dims"][0], q["dims"][1] = w, l
            q["yaw"] = q["yaw"] + math.pi / 2
        if q["kind"] != "glasses":
            q["dims"][1] = min(q["dims"][1], MAX_GRASP_W)
        q["dims"][0] = min(q["dims"][0], MAX_PICK_L)
        q["dims"][2] = max(q["dims"][2], 0.008)  # thick enough to pinch
    q["yaw"] = math.atan2(math.sin(q["yaw"]), math.cos(q["yaw"]))
    return q


def footprint_half(p):
    """Half extents of the object's footprint rectangle in its own frame (length along yaw)."""
    if p["kind"] in ("cup", "cylinder", "sphere"):
        r = p["dims"][0] / 2
        return r, r
    if p["kind"] == "glasses":
        return p["dims"][0] / 2, _glasses_depth(p) / 2
    return p["dims"][0] / 2, p["dims"][1] / 2


def _glasses_lens(p):
    """(lens radius, lens center |x|) for a glasses plan."""
    W, Hl = p["dims"][0], p["dims"][1]
    return min(0.25 * W, 0.5 * Hl), 0.25 * W


def _glasses_depth(p):
    """Footprint depth (along the body y axis): the lenses, plus the temples behind them when unfolded."""
    r, _ = _glasses_lens(p)
    if p["sim_hints"].get("folded"):
        return 2 * r + 0.006
    return 1.2 * r + 0.85 * p["dims"][0]


def _obb(p):
    hx, hy = footprint_half(p)
    c, s = math.cos(p["yaw"]), math.sin(p["yaw"])
    return p["xy"], (c, s), (-s, c), hx, hy


def _overlap(a, b, gap):
    """Minimum translation (dx, dy) that pushes b away from a, or None if they are gap apart."""
    (ca, ua, va, ax, ay), (cb, ub, vb, bx, by) = a, b
    d = (cb[0] - ca[0], cb[1] - ca[1])
    best = None
    for axis in (ua, va, ub, vb):
        ra = ax * abs(ua[0] * axis[0] + ua[1] * axis[1]) + ay * abs(va[0] * axis[0] + va[1] * axis[1])
        rb = bx * abs(ub[0] * axis[0] + ub[1] * axis[1]) + by * abs(vb[0] * axis[0] + vb[1] * axis[1])
        proj = d[0] * axis[0] + d[1] * axis[1]
        pen = ra + rb + gap - abs(proj)
        if pen <= 0:
            return None
        if best is None or pen < best[0]:
            sign = 1.0 if proj >= 0 else -1.0
            best = (pen, axis[0] * sign, axis[1] * sign)
    return best[0] * best[1], best[0] * best[2]


def _aabb_half(p):
    hx, hy = footprint_half(p)
    c, s = abs(math.cos(p["yaw"])), abs(math.sin(p["yaw"]))
    return hx * c + hy * s, hx * s + hy * c


def _nudge(plans, containers, iters=400, gap=GAP):
    """Push overlapping footprints apart (smaller objects move more), out of containers, and back
    inside the table (pickable objects: inside WORKSPACE). -> True when nothing overlaps."""
    keep_out = []
    for c in containers.values():
        h = c["inner_half"] + WALL_T
        keep_out.append(((c["xy"][0], c["xy"][1]), (1.0, 0.0), (0.0, 1.0), h, h))
    for _ in range(iters):
        moved = False
        obbs = [_obb(p) for p in plans]
        for i in range(len(plans)):
            for j in range(i + 1, len(plans)):
                mtv = _overlap(obbs[i], obbs[j], gap)
                if mtv is None:
                    continue
                ai = plans[i]["dims"][0] * plans[i]["dims"][1]
                aj = plans[j]["dims"][0] * plans[j]["dims"][1]
                wi, wj = aj / (ai + aj), ai / (ai + aj)  # the smaller object takes the bigger share
                f = 0.55
                plans[i]["xy"][0] -= mtv[0] * wi * f
                plans[i]["xy"][1] -= mtv[1] * wi * f
                plans[j]["xy"][0] += mtv[0] * wj * f
                plans[j]["xy"][1] += mtv[1] * wj * f
                moved = True
            for ko in keep_out:
                mtv = _overlap(ko, _obb(plans[i]), GAP)
                if mtv is not None:
                    plans[i]["xy"][0] += mtv[0] * 1.02
                    plans[i]["xy"][1] += mtv[1] * 1.02
                    moved = True
        for p in plans:
            hx, hy = _aabb_half(p)
            if p["movable"]:
                (x0, x1), (y0, y1) = WORKSPACE["x"], WORKSPACE["y"]
                lim = ((x0 + 0.02, x1 - 0.02), (y0 + 0.02, y1 - 0.02))
            else:
                tx, ty = TABLE["half"]
                x_min = max(-tx + TABLE_MARGIN, ARM_BASE_XY[0] + 0.14)  # not under the arm base
                lim = ((x_min + hx, tx - TABLE_MARGIN - hx), (-ty + TABLE_MARGIN + hy, ty - TABLE_MARGIN - hy))
            for a in (0, 1):
                lo, hi = lim[a]
                if lo > hi:
                    lo = hi = (lo + hi) / 2
                v = min(max(p["xy"][a], lo), hi)
                if v != p["xy"][a]:
                    p["xy"][a] = v
                    moved = True
        if not moved:
            return True
    obbs = [_obb(p) for p in plans]
    return not any(_overlap(obbs[i], obbs[j], GAP * 0.3) for i in range(len(plans)) for j in range(i + 1, len(plans)))


# ---------------------------------------------------------------- MuJoCo model
def _yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw]


ARM_BODIES = ("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand",
              "left_finger", "right_finger")


def build_model(spec):
    """Sim spec -> (mujoco.MjModel, layout). layout = plan_layout(spec) plus per-object geometry
    details the Sim needs (half height, ball body names, weld names)."""
    import mujoco

    layout = plan_layout(spec)
    tex = {"objects": {}, "mat": None, "warnings": []}
    try:  # photo textures are cosmetic: any failure leaves plain colors
        from . import textures

        tex = textures.build_textures(spec, layout)
    except Exception as e:  # noqa: BLE001
        tex["warnings"].append(f"textures: {type(e).__name__}: {e}, plain colors")
    layout["warnings"] += tex["warnings"]
    layout["textured"] = sorted(tex["objects"])
    ms = mujoco.MjSpec.from_file(str(SCENE_XML))
    for b in ARM_BODIES:  # the position actuators then track without gravity sag
        ms.body(b).gravcomp = 1
    top = ms.light("top")  # the Panda's tracking light: no arm shadow over the desk, and dimmer
    top.castshadow = False
    top.diffuse = [0.35, 0.35, 0.35]
    wb = ms.worldbody

    for name, c in layout["containers"].items():
        _add_container(ms, wb, name, c)

    if tex["mat"]:
        _add_desk_mat(ms, wb, tex["mat"])
    for p in layout["objects"]:
        if p["body_name"] in tex["objects"]:
            p["material"] = _add_texture(ms, f"obj_{p['body_name']}", tex["objects"][p["body_name"]])
            p["side_rgba"] = tex.get("rgba", {}).get(p["body_name"])
        _add_object(ms, wb, p)
    layout["movable"] = [p["body_name"] for p in layout["objects"] if p["movable"]]
    for body in layout["movable"]:
        e = ms.add_equality()
        e.type = mujoco.mjtEq.mjEQ_WELD
        e.objtype = mujoco.mjtObj.mjOBJ_BODY
        e.name = f"grasp_{body}"
        e.name1 = "hand"
        e.name2 = body
        e.active = False
        e.solref = [0.004, 1.0]
        e.solimp = [0.95, 0.99, 0.001, 0.5, 2]
    ms.option.timestep = TIMESTEP
    model = ms.compile()
    return model, layout


def _geom(body, mj, gtype, size, rgba, pos=(0, 0, 0), quat=(1, 0, 0, 0), mass=None, friction=(1.0, 0.005, 0.0001),
          condim=3, name=None):
    g = body.add_geom()
    g.type = gtype
    g.size = list(size) + [0.0] * (3 - len(size))
    g.rgba = list(rgba)
    g.pos = list(pos)
    g.quat = list(quat)
    g.friction = list(friction)
    g.condim = condim
    if mass is not None:
        g.mass = mass
    if name:
        g.name = name
    return g


def _add_texture(ms, name, png):
    """2D texture + material from a PNG -> material name (MuJoCo maps a 2D texture onto each face of a box)."""
    import mujoco

    t = ms.add_texture()
    t.name = f"tex_{name}"
    t.type = mujoco.mjtTexture.mjTEXTURE_2D
    t.file = str(png)
    m = ms.add_material()
    m.name = f"mat_{name}"
    m.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = t.name
    m.specular = 0.1
    m.shininess = 0.1
    return m.name


def _add_desk_mat(ms, wb, mat):
    """Visual-only sheet over WORKSPACE showing the photo's desk with the objects painted out."""
    import mujoco

    (x0, x1), (y0, y1) = mat["x"], mat["y"]
    g = _geom(wb, mujoco, mujoco.mjtGeom.mjGEOM_BOX, [(x1 - x0) / 2, (y1 - y0) / 2, 0.0005], [1, 1, 1, 1],
              pos=[(x0 + x1) / 2, (y0 + y1) / 2, TABLE_Z + 0.0005], name="desk_mat")
    g.contype = g.conaffinity = 0
    g.group = 2  # rendered, but ignored by the sim's surface ray casts (groups 0, 1, 4)
    g.material = _add_texture(ms, "desk_mat", mat["texture"])


def _add_container(ms, wb, name, c):
    import mujoco

    x, y = c["xy"]
    h, t, wall_h = c["inner_half"], WALL_T, c["wall_h"]
    body = wb.add_body(name=f"container_{name}", pos=[x, y, TABLE_Z])
    rgba = CONTAINER_RGBA[name]
    BOX = mujoco.mjtGeom.mjGEOM_BOX
    _geom(body, mujoco, BOX, [h + t, h + t, t / 2], rgba, pos=[0, 0, t / 2], friction=(1.2, 0.005, 0.0001),
          name=f"{name}_floor")
    wall_c = [r * 0.82 for r in rgba[:3]] + [1]
    zc = (wall_h + 0.0) / 2
    for i, (dx, dy, sx, sy) in enumerate([(h + t / 2, 0, t / 2, h + t), (-h - t / 2, 0, t / 2, h + t),
                                          (0, h + t / 2, h + t, t / 2), (0, -h - t / 2, h + t, t / 2)]):
        _geom(body, mujoco, BOX, [sx, sy, wall_h / 2], wall_c, pos=[dx, dy, zc], name=f"{name}_wall{i}")


def _add_object(ms, wb, p):
    import mujoco

    G = mujoco.mjtGeom
    x, y = p["xy"]
    L, W, H = p["dims"]
    kind = p["kind"]
    quat = _yaw_quat(p["yaw"])
    if kind == "glasses":
        H = max(H, 0.012)
    z = TABLE_Z + H / 2 + 0.0005
    p["half_h"] = H / 2
    lenses_down = bool(p["sim_hints"].get("lenses_down", p["attributes"].get("lenses_down", False)))
    if kind == "glasses" and not lenses_down:
        quat = _quat_mul(quat, [0.0, 1.0, 0.0, 0.0])  # flipped over the frame axis: lenses up
    body = wb.add_body(name=p["body_name"], pos=[x, y, z], quat=quat)
    body.add_freejoint(name=f"{p['body_name']}_free")
    rgba = p["rgba"]
    if kind == "box":
        mass = min(1.5, max(0.02, 400 * L * W * H))
        _geom(body, mujoco, G.mjGEOM_BOX, [L / 2, W / 2, H / 2], p.get("side_rgba") or rgba, mass=mass,
              friction=(1.0, 0.005, 0.0001))
        if p.get("material"):  # the photo crop on a thin visual-only decal on the top face
            d = _geom(body, mujoco, G.mjGEOM_BOX, [L / 2, W / 2, 0.0004], [1, 1, 1, 1], pos=[0, 0, H / 2 + 0.0004],
                      mass=1e-5, name=f"{p['body_name']}_decal")
            d.contype = d.conaffinity = 0
            d.group = 2
            d.material = p["material"]
    elif kind == "ellipsoid":
        _geom(body, mujoco, G.mjGEOM_ELLIPSOID, [L / 2, W / 2, H / 2], rgba, mass=0.02, condim=6,
              friction=(1.0, 0.02, 0.002))
    elif kind == "cylinder":
        _geom(body, mujoco, G.mjGEOM_CYLINDER, [L / 2, H / 2], rgba, mass=max(0.01, 300 * L * L * H), condim=6,
              friction=(1.0, 0.02, 0.002))
    elif kind == "cup":
        _add_cup(ms, wb, body, p)
    elif kind == "glasses":
        _add_glasses(body, p)
    else:
        _geom(body, mujoco, G.mjGEOM_BOX, [L / 2, W / 2, H / 2], rgba, mass=0.05)


def _add_cup(ms, wb, body, p, n_seg=18):
    """Open cylinder: floor disc + n_seg thin wall boxes, translucent so the liquid shows; plus balls."""
    import mujoco

    G = mujoco.mjtGeom
    r_in, h_in = p["r_in"], p["h_in"]
    H = h_in + CUP_FLOOR_T
    p["half_h"] = H / 2
    r_mid = r_in + CUP_WALL_T / 2
    glass = list(p["rgba"][:3]) + [0.35]
    rim = [c * 0.8 for c in p["rgba"][:3]] + [1.0]
    _geom(body, mujoco, G.mjGEOM_CYLINDER, [r_in + CUP_WALL_T, CUP_FLOOR_T / 2], rim, pos=[0, 0, -H / 2 + CUP_FLOOR_T / 2],
          mass=0.06, friction=(1.2, 0.005, 0.0001), name=f"{p['body_name']}_floor")
    seg_half = math.pi * r_mid / n_seg * 1.08
    for i in range(n_seg):
        a = 2 * math.pi * i / n_seg
        _geom(body, mujoco, G.mjGEOM_BOX, [CUP_WALL_T / 2, seg_half, h_in / 2], glass,
              pos=[r_mid * math.cos(a), r_mid * math.sin(a), -H / 2 + CUP_FLOOR_T + h_in / 2],
              quat=_yaw_quat(a), mass=0.002, friction=(0.6, 0.005, 0.0001))
    # rim ring markers (opaque, thin) so the cup reads well from above
    # liquid balls: a random loose pile (a crystal-like packed pile would move as one solid block
    # instead of sloshing), dropped in from just above the cup floor
    import random

    rng = random.Random(p["body_name"])
    x, y = p["xy"]
    z_floor = TABLE_Z + 0.0005 + CUP_FLOOR_T
    r_max = r_in - BALL_R - 0.0008
    placed = []
    z = z_floor + BALL_R + 0.0005
    while len(placed) < p["n_balls"]:
        for _ in range(60):
            a, r = rng.uniform(0, 2 * math.pi), r_max * math.sqrt(rng.random())
            c = (r * math.cos(a), r * math.sin(a), z)
            if all(math.dist(c, q) >= 2 * BALL_R + 0.0004 for q in placed):
                placed.append(c)
                break
        else:
            z += 0.003
    p["balls"] = []
    for n, (dx, dy, bz) in enumerate(placed):
        name = f"{p['body_name']}_ball{n}"
        b = wb.add_body(name=name, pos=[x + dx, y + dy, bz])
        b.add_freejoint(name=f"{name}_free")
        g = _geom(b, mujoco, G.mjGEOM_SPHERE, [BALL_R], BALL_RGBA, mass=0.0009, friction=(BALL_FRICTION, 0.0, 0.0), condim=3)
        g.priority = 1  # MuJoCo otherwise uses the larger friction of the pair: the cup's would glue the pile in place
        p["balls"].append(name)


def _add_glasses(body, p):
    """Eyeglasses in the frame's own axes: x = hinge to hinge, y = lens height (bridge at +y),
    z = up. Two rimmed lens discs, a bridge, and two temples (unfolded: behind the frame; folded:
    across it)."""
    import mujoco

    G = mujoco.mjtGeom
    W = p["dims"][0]
    Hl = p["dims"][1]
    H = max(p["dims"][2], 0.012)
    frame = p["rgba"]
    lens = [0.75, 0.88, 0.97, 0.55]
    r, cx = _glasses_lens(p)
    folded = bool(p["sim_hints"].get("folded"))
    temple_len = 0.85 * W
    # body origin = center of the footprint; the frame (lenses, bridge) sits at +y, unfolded temples behind it
    y0 = _glasses_depth(p) / 2 - r
    zb = -H / 2  # the lens plane sits at the bottom of the bounding box
    t = 0.0015
    for sx in (-1, 1):
        _geom(body, mujoco, G.mjGEOM_CYLINDER, [r, t], frame, pos=[sx * cx, y0, zb + t], mass=0.006, friction=(1.0, 0.01, 0.001))
        g = _geom(body, mujoco, G.mjGEOM_CYLINDER, [r * 0.82, t], lens, pos=[sx * cx, y0, zb + 2 * t + 0.0002], mass=0.001)
        g.contype = g.conaffinity = 0
    bridge_half = max(0.004, cx - r)
    p["bridge_local"] = [0.0, y0 + 0.45 * r, zb + 0.004]
    _geom(body, mujoco, G.mjGEOM_BOX, [bridge_half + 0.002, 0.003, 0.003], frame, pos=p["bridge_local"], mass=0.002,
          name=f"{p['body_name']}_bridge")
    hinge_x = cx + r
    for sx in (-1, 1):
        if folded:
            _geom(body, mujoco, G.mjGEOM_BOX, [W * 0.42, 0.0025, 0.002], frame,
                  pos=[-sx * 0.04 * W, y0 - 0.6 * r + sx * 0.003, zb + 2 * t + 0.003 + (0.004 if sx > 0 else 0)], mass=0.003)
        else:
            _geom(body, mujoco, G.mjGEOM_BOX, [0.0025, temple_len / 2, 0.002], frame,
                  pos=[sx * hinge_x, y0 - temple_len / 2 - 0.2 * r, zb + 0.006], mass=0.003)
        # hinge block
        _geom(body, mujoco, G.mjGEOM_BOX, [0.003, 0.004, 0.004], frame, pos=[sx * hinge_x, y0 + 0.1 * r, zb + 0.004], mass=0.001)
    p["half_h"] = H / 2
