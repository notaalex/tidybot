"""Gemma's raw scene analysis -> validated objects with sim positions, risk, and decisions; choices -> plan.

Deterministic and HTTP-free: the server and scripts/test_risk.py call it directly.

Coordinates: Gemma's points are normalized with the stored photo's real size (brain.normalize_point), then mapped
through the desk quadrilateral onto the robot's workspace (scene.WORKSPACE) with real2sim.table_homography.
The photographed desk is much bigger than the workspace, so real-world distances use `scale`
(real meters per sim meter, from Gemma's desk_size_m estimate).
"""
import math
import re
from typing import Literal, Optional, Union

from pydantic import BaseModel

from . import placement, risk
from .brain import normalize_point
from .real2sim import map_points, table_homography
from .scene import SHAPES, WORKSPACE

KNOWN_SHAPES = set(SHAPES) | {"cup_liquid", "glasses"}
CATEGORIES = ("pen", "trash", "drink", "glasses", "electronic", "container", "other")
CONTAINER_TYPES = ("cup", "bin", "tray")
SIZE_CLASSES = ("small", "medium", "large")
LIQUIDS = ("none", "partial", "full")
BOOL_ATTRS = ("fragile", "sharp", "hot", "electronic", "near_edge", "tipped", "stacked", "lenses_down", "folded")
DECISIONS = ("normal", "careful", "skip", "leave")
DEFAULT_DESK_SIZE_M = (1.2, 0.6)
EDGE_MARGIN_M = 0.03   # keep spawned objects this far inside the workspace
MIN_DESK_AREA = 0.20   # desk quadrilateral must cover at least this share of the photo
NO_DESK_WARNING = "Desk edges not found: positions assume the photo shows the whole desk from above"
RUN_ORDER = {"low": 0, "medium": 1, "high": 2}  # overridden High items run last
RELATIONS = ("next_to", "left_of", "right_of", "in_front_of", "behind", "on_top_of")
REGIONS = ("left", "right", "front", "back", "center", "front_left", "front_right", "back_left", "back_right")
RELATION_WORDS = {"next_to": "next to", "left_of": "left of", "right_of": "right of", "in_front_of": "in front of",
                  "behind": "behind", "on_top_of": "on top of"}
REGION_WORDS = {"left": "the left side of the desk", "right": "the right side of the desk",
                "front": "the front of the desk", "back": "the back of the desk", "center": "the middle of the desk",
                "front_left": "the front left corner of the desk", "front_right": "the front right corner of the desk",
                "back_left": "the back left corner of the desk", "back_right": "the back right corner of the desk"}
LEVEL_WORDS = {"low": "Low", "medium": "Medium", "high": "High", "never": "Never"}


class PlanError(ValueError):
    """A choice the rules don't allow; the message names the object and the allowed choices."""


# ---------------------------------------------------------------- validated output (Pydantic)
Point = tuple[float, float]


class Attributes(BaseModel):
    liquid: Literal["none", "partial", "full"]
    open: bool
    fragile: bool
    sharp: bool
    hot: bool
    electronic: bool
    near_edge: bool
    tipped: bool
    stacked: bool
    lenses_down: bool
    folded: bool
    orientation: str


class Handling(BaseModel):
    approach: Literal["top", "side"]
    yaw_deg: float
    speed: Literal["slow", "normal", "fast"]
    keep_upright: bool
    grip: Literal["gentle", "normal", "firm"]
    release_height_cm: float
    place: str


class Placement(BaseModel):
    """A spot on the desk: beside another object (relation + ref) or a desk region. As seen in the photo:
    left = image left = -x, front = image bottom = -y."""
    relation: Literal["next_to", "left_of", "right_of", "in_front_of", "behind", "on_top_of", "region"]
    ref_id: Optional[int]
    ref_name: Optional[str]
    region: Optional[Literal["left", "right", "front", "back", "center", "front_left", "front_right", "back_left",
                             "back_right"]]


class Risk(BaseModel):
    level: Literal["low", "medium", "high", "never"]
    reasons: list[str]


class ReviewedObject(BaseModel):
    id: int
    name: str
    category: Literal["pen", "trash", "drink", "glasses", "electronic", "container", "other"]
    container_type: Optional[Literal["cup", "bin", "tray"]]
    shape: str
    size_class: Literal["small", "medium", "large"]
    color_hex: str
    rgba: list[float]
    point: Point
    box: Optional[tuple[float, float, float, float]]
    endpoints: Optional[tuple[Point, Point]]
    xy: Point
    yaw: float
    footprint: Optional[tuple[Point, Point]]
    endpoints_xy: Optional[tuple[Point, Point]]
    target: bool
    destination: Optional[Union[Literal["cup", "bin", "tray"], Placement]]
    destination_text: Optional[str]
    stack: bool            # the instruction asks to stack it (on_top_of): needs the user's OK
    size_cm: Optional[tuple[float, float, float]]
    attributes: Attributes
    handling: Handling
    handling_by_decision: dict[Literal["normal", "careful"], Handling]
    handling_text: dict[Literal["normal", "careful"], str]
    reason: str
    risk: Risk
    default_decision: Literal["normal", "careful", "skip", "leave"]
    allowed_decisions: list[Literal["normal", "careful", "skip", "leave"]]


# ---------------------------------------------------------------- coercion helpers
def _r(v, nd=3):
    return round(float(v), nd)


def _xy(p, size, fmt):
    """[a, b] in Gemma's format -> pixel (x, y) clamped to the image, or None."""
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        return None
    try:
        x, y = normalize_point(p, size[0], size[1], fmt)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (_r(min(max(x, 0), size[0]), 1), _r(min(max(y, 0), size[1]), 1))


def _box(b, size, fmt):
    """[x_min, y_min, x_max, y_max] (as two points in Gemma's format) -> sorted pixel box, or None."""
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return None
    p, q = _xy(b[:2], size, fmt), _xy(b[2:], size, fmt)
    if p is None or q is None:
        return None
    return (min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]))


def _choice(value, allowed, default, field, label, warn):
    v = value.strip().lower() if isinstance(value, str) else value
    if v in allowed:
        return v
    warn(f"{label}: {'missing' if value is None else f'unknown {value!r} for'} {field}, using {default!r}")
    return default


def rgba_from_hex(h):
    if isinstance(h, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", h.strip()):
        h = h.strip().lstrip("#")
        return [_r(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4)] + [1.0]
    return [0.5, 0.5, 0.5, 1.0]


def _attributes(o, label, warn):
    """Spec form ("attributes": {...}) or compact form ("liquid" + "flags": [true attributes]) -> Attributes dict."""
    attrs = o.get("attributes") if isinstance(o.get("attributes"), dict) else None
    src = attrs if attrs is not None else o
    # A missing liquid assumes some liquid only for drinks: replies often leave it out on chip bags and phones.
    liquid_default = "partial" if o.get("category") == "drink" else "none"
    out = {"liquid": _choice(src.get("liquid"), LIQUIDS, liquid_default, "liquid", label, warn)}
    if attrs is not None:
        missing = [k for k in BOOL_ATTRS if not isinstance(attrs.get(k), bool)]
        if missing:
            warn(f"{label}: missing {', '.join(missing)}, using false")
        out.update({k: attrs.get(k) is True for k in BOOL_ATTRS})
    else:
        flags = o.get("flags")
        if not isinstance(flags, list):
            warn(f"{label}: missing flags, using none")
            flags = []
        unknown = [f for f in flags if f not in BOOL_ATTRS and f != "open"]
        if unknown:
            warn(f"{label}: ignored unknown flags {', '.join(map(str, unknown))}")
        out.update({k: k in flags for k in BOOL_ATTRS})
    out["open"] = _open(src, o, out["liquid"], label, warn)
    orientation = src.get("orientation")
    out["orientation"] = orientation.strip()[:120] if isinstance(orientation, str) else ""
    return out


def _open(src, o, liquid, label, warn):
    """Open-liquid rule: an uncapped container. Missing or invalid with liquid -> True (assume risk), else False.
    Accepts "open": bool (either form) or "open" inside the compact form's flags."""
    value = src.get("open")
    if not isinstance(value, bool) and isinstance(o.get("flags"), list) and "open" in o["flags"]:
        value = True
    if isinstance(value, bool):
        return value
    if liquid != "none":
        warn(f"{label}: {'missing' if value is None else f'invalid {value!r} for'} open, assuming it has no cap or lid")
        return True
    return False


def _clean(o, n, size, fmt, warn):
    """One raw Gemma object -> clean dict in pixel coordinates, or None when it has no usable point."""
    if not isinstance(o, dict):
        warn(f"Object #{n} is not a JSON object, dropped")
        return None
    name = o["name"].strip()[:60] if isinstance(o.get("name"), str) and o["name"].strip() else ""
    label = f"'{name}'" if name else f"object #{n}"
    point = _xy(o.get("point"), size, fmt)
    if point is None:
        warn(f"{label}: no usable point, dropped")
        return None
    category = _choice(o.get("category"), CATEGORIES, "other", "category", label, warn)
    attributes = _attributes(o, label, warn)
    if category == "electronic":
        attributes["electronic"] = True
    shape = _choice(o.get("shape"), KNOWN_SHAPES, "box", "shape", label, warn)
    if category == "drink" and attributes["liquid"] != "none" and shape not in ("cup_liquid", "can"):
        warn(f"{label}: a drink holding liquid, simulated as cup_liquid instead of {shape}")
        shape = "cup_liquid"
    is_container = category == "container"
    container_type = (_choice(o.get("container_type"), CONTAINER_TYPES, "tray", "container_type", label, warn)
                      if is_container else None)
    target = o.get("target")
    if not isinstance(target, bool):
        warn(f"{label}: missing target, assuming it is not in the instruction")
        target = False
    target = target and not is_container
    size_cm = o.get("size_cm")
    if isinstance(size_cm, (list, tuple)) and len(size_cm) == 3 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 300 for v in size_cm) \
            and min(size_cm[:2]) > 0:
        size_cm = tuple(_r(max(v, 0.1), 1) for v in size_cm)  # stickers come back 0 cm high
    else:
        if size_cm is not None:
            warn(f"{label}: ignored invalid size_cm {size_cm!r}")
        size_cm = None
    endpoints = o.get("endpoints")
    if isinstance(endpoints, (list, tuple)) and len(endpoints) == 2:
        endpoints = (_xy(endpoints[0], size, fmt), _xy(endpoints[1], size, fmt))
        endpoints = endpoints if None not in endpoints and endpoints[0] != endpoints[1] else None
    else:
        endpoints = None
    color = o.get("color_hex")
    return {
        "id": o.get("id"), "name": name or "object", "category": category, "container_type": container_type,
        "shape": shape, "size_class": _choice(o.get("size_class"), SIZE_CLASSES, "medium", "size_class", label, warn),
        "color_hex": color.strip() if isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color.strip())
        else "#808080",
        "rgba": rgba_from_hex(color), "point": point, "box": _box(o.get("box"), size, fmt), "endpoints": endpoints,
        "target": target, "raw_destination": o.get("destination") if target else None, "size_cm": size_cm,
        "attributes": attributes,
        "raw_handling": o.get("handling"),
        "reason": o["reason"].strip()[:240] if isinstance(o.get("reason"), str) else "",
    }


def _unique_names(objects):
    seen = {}
    for o in objects:
        key = o["name"].lower()
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            o["name"] = f"{o['name']} {seen[key]}"


def default_destination(category):
    """The container rule when the instruction names no usable place: cup for pens, bin for trash, tray otherwise."""
    return {"pen": "cup", "trash": "bin"}.get(category, "tray")


def _destination(o, by_id, warn):
    """Gemma's destination for a target -> container name or Placement dict; anything unusable -> the container
    default, with a warning naming the object. Non-targets -> None."""
    d = o.pop("raw_destination")
    if not o["target"]:
        return None
    label, fallback = f"'{o['name']}'", default_destination(o["category"])
    if isinstance(d, str) and d.strip().lower() in CONTAINER_TYPES:
        return d.strip().lower()
    if isinstance(d, str) and d.strip().lower() in REGIONS:  # a bare region name
        return {"relation": "region", "ref_id": None, "ref_name": None, "region": d.strip().lower()}
    if isinstance(d, dict):
        rel = d.get("relation").strip().lower() if isinstance(d.get("relation"), str) else d.get("relation")
        if rel == "region":
            region = d.get("region").strip().lower() if isinstance(d.get("region"), str) else d.get("region")
            if region in REGIONS:
                return {"relation": "region", "ref_id": None, "ref_name": None, "region": region}
            why = f"unknown desk region {region!r}"
        elif rel in RELATIONS:
            ref = d.get("ref", d.get("ref_id"))
            if isinstance(ref, str) and ref.strip().isdigit():
                ref = int(ref.strip())
            if isinstance(ref, str):  # a name instead of an id
                ref = next((x["id"] for x in by_id.values() if x["name"].lower() == ref.strip().lower()), ref)
            r = by_id.get(ref) if isinstance(ref, int) and not isinstance(ref, bool) else None
            if r is None:
                why = f"{'missing' if ref is None else f'unknown'} reference object {'' if ref is None else repr(ref)}".rstrip()
            elif r is o:
                why = "it can't be placed relative to itself"
            else:  # a moved ref (a group member) is checked once every destination is known: _check_group_refs
                return {"relation": rel, "ref_id": r["id"], "ref_name": r["name"], "region": None}
        else:
            why = f"unknown relation {rel!r}"
    else:
        why = "missing destination" if d is None else f"unknown destination {d!r}"
    warn(f"{label}: {why}, so it goes to the {fallback}")
    return fallback


def _check_group_refs(objects, by_id, warn):
    """Groups: a target may go next to another target only when that one is placed on the table too (not into a
    container) and the references don't loop. Otherwise -> the container default, with a warning."""
    changed = True
    while changed:
        changed = False
        for o in objects:
            d = o["destination"]
            if not isinstance(d, dict) or d["ref_id"] is None or not by_id[d["ref_id"]]["target"]:
                continue
            r, seen, why = by_id[d["ref_id"]], {o["id"]}, None
            if not isinstance(r["destination"], dict):
                why = f"its reference '{r['name']}' goes to the {r['destination']}"
            else:
                cur = r
                while isinstance(cur["destination"], dict) and cur["destination"]["ref_id"] is not None \
                        and by_id[cur["destination"]["ref_id"]]["target"]:
                    if cur["id"] in seen:
                        why = f"its reference '{r['name']}' is placed relative to it (a loop)"
                        break
                    seen.add(cur["id"])
                    cur = by_id[cur["destination"]["ref_id"]]
            if why:
                o["destination"] = default_destination(o["category"])
                warn(f"'{o['name']}': {why}, so it goes to the {o['destination']}")
                changed = True


def destination_text(dest, stacked=None):
    """Destination in words: "the bin", "next to the Fritos bag", "the left side of the desk", "on top of the black
    phone". stacked=False turns an on_top_of into next_to (not confirmed)."""
    if dest is None:
        return None
    if isinstance(dest, str):
        return f"the {dest}"
    if dest["relation"] == "region":
        return REGION_WORDS[dest["region"]]
    rel = "next_to" if dest["relation"] == "on_top_of" and stacked is False else dest["relation"]
    return f"{RELATION_WORDS[rel]} the {dest['ref_name']}"


# ---------------------------------------------------------------- desk corners and mapping
def sort_corners(pts):
    """4 pixel points -> top-left, top-right, bottom-right, bottom-left (clockwise on screen, from min x + y)."""
    cx = sum(p[0] for p in pts) / 4
    cy = sum(p[1] for p in pts) / 4
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    start = min(range(4), key=lambda i: (ordered[i][0] + ordered[i][1], ordered[i][0]))
    return ordered[start:] + ordered[:start]


def _convex_area(q):
    """Area of quadrilateral q (screen-clockwise order) if it is strictly convex, else 0."""
    crosses = []
    for i in range(4):
        (x0, y0), (x1, y1), (x2, y2) = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        crosses.append((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1))
    if not all(c > 0 for c in crosses):
        return 0.0
    return abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4))) / 2


def desk_quad(raw_corners, size, fmt):
    """Gemma's desk_corners -> (sorted pixel corners, "desk_corners") or (image frame, "image_frame")."""
    W, H = size
    if isinstance(raw_corners, (list, tuple)) and len(raw_corners) == 4:
        pts = [_xy(p, size, fmt) for p in raw_corners]
        if None not in pts:
            q = sort_corners(pts)
            if _convex_area(q) >= MIN_DESK_AREA * W * H:
                return [list(p) for p in q], "desk_corners"
    return [[0, 0], [W, 0], [W, H], [0, H]], "image_frame"


def _clamp_ws(x, y, margin):
    (x0, x1), (y0, y1) = WORKSPACE["x"], WORKSPACE["y"]
    return (_r(min(max(x, x0 + margin), x1 - margin)), _r(min(max(y, y0 + margin), y1 - margin)))


def desk_scale(raw_size, warn):
    """Gemma's desk_size_m -> ((width, depth) in m, (sx, sy) real meters per sim meter)."""
    ok = (isinstance(raw_size, (list, tuple)) and len(raw_size) == 2
          and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0.1 <= v <= 10 for v in raw_size))
    if not ok:
        warn(f"Desk size unknown: real distances assume a {DEFAULT_DESK_SIZE_M[0]:g} x "
             f"{DEFAULT_DESK_SIZE_M[1]:g} m desk")
    w, d = (float(raw_size[0]), float(raw_size[1])) if ok else DEFAULT_DESK_SIZE_M
    ws_w = WORKSPACE["x"][1] - WORKSPACE["x"][0]
    ws_d = WORKSPACE["y"][1] - WORKSPACE["y"][0]
    return (_r(w, 2), _r(d, 2)), (_r(w / ws_w), _r(d / ws_d))


def decision_options(obj):
    """-> (default_decision, allowed_decisions), from the table in prompts/web-demo.md section 6.1."""
    if not obj["target"] or obj["category"] == "container":
        return "leave", ["leave"]
    return {
        "low": ("normal", ["normal", "careful", "skip"]),
        "medium": ("careful", ["careful", "normal", "skip"]),
        "high": ("skip", ["skip", "careful"]),
        "never": ("skip", ["skip"]),
    }[obj["risk"]["level"]]


# ---------------------------------------------------------------- analysis
def build_analysis(raw, image_size, fmt, never_tier=None):
    """Raw Gemma JSON -> {"objects", "desk_corners", "mapping", "warnings", "desk_size_m", "scale", "summary"}."""
    warnings = []
    warn = warnings.append
    raw = raw if isinstance(raw, dict) else {}
    raw_objects = raw.get("objects") if isinstance(raw.get("objects"), list) else []
    objects = [c for n, o in enumerate(raw_objects, 1) if (c := _clean(o, n, image_size, fmt, warn)) is not None]

    ids = [o["id"] for o in objects]
    if not all(isinstance(i, int) and not isinstance(i, bool) and i > 0 for i in ids) or len(set(ids)) != len(ids):
        if objects:
            warn(f"Object ids were missing or repeated, renumbered 1 to {len(objects)}")
        for i, o in enumerate(objects, 1):
            o["id"] = i
    _unique_names(objects)
    by_id = {o["id"]: o for o in objects}
    for o in objects:
        d = o["raw_destination"]
        ref = by_id.get(d.get("ref")) if o["target"] and isinstance(d, dict) and d.get("relation") in RELATIONS \
            else None
        if ref is not None and ref is not o and ref["target"] and ref["raw_destination"] is None:
            ref["target"] = False
            warn(f"'{ref['name']}' stays in place: it is the reference for '{o['name']}'")
    for o in objects:
        o["destination"] = _destination(o, by_id, warn)
    _check_group_refs(objects, by_id, warn)
    for o in objects:
        o["destination_text"] = destination_text(o["destination"])
        o["stack"] = isinstance(o["destination"], dict) and o["destination"]["relation"] == "on_top_of"

    corners, mapping = desk_quad(raw.get("desk_corners"), image_size, fmt)
    if mapping == "image_frame":
        warn(NO_DESK_WARNING)
    desk_size_m, scale = desk_scale(raw.get("desk_size_m"), warn)
    H = table_homography(corners)
    (wx0, wx1), (wy0, wy1) = WORKSPACE["x"], WORKSPACE["y"]

    for o in objects:
        o["xy"] = _clamp_ws(*map_points(H, [o["point"]])[0], EDGE_MARGIN_M)
        if o["box"]:
            x0, y0, x1, y1 = o["box"]
            m = map_points(H, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            lo = _clamp_ws(float(m[:, 0].min()), float(m[:, 1].min()), 0)
            hi = _clamp_ws(float(m[:, 0].max()), float(m[:, 1].max()), 0)
            o["footprint"] = (lo, hi)
        else:
            o["footprint"] = None
        if o["endpoints"]:
            (ax, ay), (bx, by) = map_points(H, list(o["endpoints"]))
            o["yaw"] = _r(math.atan2(by - ay, bx - ax))
            o["endpoints_xy"] = (_clamp_ws(ax, ay, 0), _clamp_ws(bx, by, 0))
        else:
            o["yaw"], o["endpoints_xy"] = 0.0, None

    for o in objects:
        o["risk"] = risk.assess(o, objects, never_tier=never_tier, scale=scale)
        h = o.pop("raw_handling")
        o["handling"] = risk.validate_handling(h)
        o["handling_by_decision"] = {"normal": risk.validate_handling(h), "careful": risk.careful_handling(h)}
        o["handling_text"] = {k: risk.describe_handling(v) for k, v in o["handling_by_decision"].items()}
        o["default_decision"], o["allowed_decisions"] = decision_options(o)

    objects = [ReviewedObject.model_validate(o).model_dump(mode="json") for o in objects]
    return {
        "objects": objects, "desk_corners": [[_r(x, 1), _r(y, 1)] for x, y in corners], "mapping": mapping,
        "desk_size_m": list(desk_size_m), "scale": {"x": scale[0], "y": scale[1]},
        "warnings": warnings, "summary": summarize(objects),
    }


def summarize(objects):
    """"6 objects: 2 high, 1 medium, 2 low, 1 not in your instruction. 1 container." """
    things = [o for o in objects if o["category"] != "container"]
    targets = [o for o in things if o["target"]]
    parts = [f"{n} {lvl}" for lvl in ("never", "high", "medium", "low")
             if (n := sum(o["risk"]["level"] == lvl for o in targets))]
    if (n := len(things) - len(targets)):
        parts.append(f"{n} not in your instruction")
    n_cont = len(objects) - len(things)
    text = f"{len(things)} object{'s' if len(things) != 1 else ''}"
    text += f": {', '.join(parts)}." if parts else "."
    return text + (f" {n_cont} container{'s' if n_cont != 1 else ''}." if n_cont else "")


# ---------------------------------------------------------------- plan
def _tags(reasons):
    """"Full liquid: spill risk" -> "full liquid" (the part before the colon, first letter lowered)."""
    tags = [r.split(":")[0] for r in reasons if r != "No hazards found"]
    return ", ".join(t[:1].lower() + t[1:] for t in tags)


def _rect(o):
    """Footprint (sim m) as (x0, y0, x1, y1), or a 4 cm square around xy."""
    if o.get("footprint"):
        (x0, y0), (x1, y1) = o["footprint"]
        return (x0, y0, x1, y1)
    x, y = o["xy"]
    return (x - 0.02, y - 0.02, x + 0.02, y + 0.02)


def _overlaps(a, b, pad=0.0):
    return a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad


PLACE_GAP_M = 0.015  # sim meters between the placed object and its reference
DIRS = {"left_of": (-1, 0), "right_of": (1, 0), "in_front_of": (0, -1), "behind": (0, 1)}
REGION_UV = {"left": (0.2, 0.5), "right": (0.8, 0.5), "front": (0.5, 0.2), "back": (0.5, 0.8), "center": (0.5, 0.5),
             "front_left": (0.2, 0.2), "front_right": (0.8, 0.2), "back_left": (0.2, 0.8), "back_right": (0.8, 0.8)}


def plan_spot(target, mover, rects):
    """Plan-time spot for a table placement -> [x, y] in sim meters (the spec's xy_hint).

    Fallback for placement.resolve (used only if it raises or doesn't know the region yet): beside the ref's footprint (toward the mover for next_to), else the other sides, clear of `rects`
    ({id: (x0, y0, x1, y1)}), inside scene.WORKSPACE. Stacks resolve here like next_to (xy only).
    """
    mr = _rect(mover)
    hw, hh = (mr[2] - mr[0]) / 2, (mr[3] - mr[1]) / 2
    (wx0, wx1), (wy0, wy1) = WORKSPACE["x"], WORKSPACE["y"]

    def clamp(x, y):
        return (min(max(x, wx0 + hw + 0.01), wx1 - hw - 0.01), min(max(y, wy0 + hh + 0.01), wy1 - hh - 0.01))

    def free(x, y):
        r = (x - hw, y - hh, x + hw, y + hh)
        return not any(_overlaps(r, q, 0.005) for oid, q in rects.items() if oid != mover["id"])

    if target["relation"] == "region":
        u, v = REGION_UV[target["region"]]
        cx, cy = wx0 + u * (wx1 - wx0), wy0 + v * (wy1 - wy0)
        cands = sorted(((cx + dx * 0.02, cy + dy * 0.02) for dx in range(-5, 6) for dy in range(-5, 6)),
                       key=lambda p: math.hypot(p[0] - cx, p[1] - cy))
    else:
        rr = rects.get(target["ref_id"]) or (0, 0, 0, 0)
        rx, ry = (rr[0] + rr[2]) / 2, (rr[1] + rr[3]) / 2
        if target["relation"] in DIRS:
            first = DIRS[target["relation"]]
        else:  # next_to (and unconfirmed or xy-only on_top_of): the side facing the mover
            dx, dy = mover["xy"][0] - rx, mover["xy"][1] - ry
            first = (1 if dx >= 0 else -1, 0) if abs(dx) >= abs(dy) else (0, 1 if dy >= 0 else -1)
        order = [first] + [d for d in ((1, 0), (-1, 0), (0, 1), (0, -1)) if d != first]
        cands = [(rx + d[0] * ((rr[2] - rr[0]) / 2 + hw + PLACE_GAP_M),
                  ry + d[1] * ((rr[3] - rr[1]) / 2 + hh + PLACE_GAP_M)) for d in order]
    cands = [clamp(*c) for c in cands]
    x, y = next((c for c in cands if free(*c)), cands[0])
    return [_r(x), _r(y)]


def build_plan(objects, choices, stacks=None):
    """objects (from build_analysis) + {object_id: decision} (+ {object_id: True} for confirmed stacks)
    -> {"move", "skip", "leave"}.

    Missing choices take the default; a disallowed choice raises PlanError naming the object. Table placements get
    place "table", a target with the plan-time xy_hint, and allow_stack (only for a confirmed on_top_of).
    """
    by_id = {o["id"]: o for o in objects}
    parsed = {}
    for k, v in (choices or {}).items():
        try:
            oid = int(k)
        except (TypeError, ValueError):
            raise PlanError(f"Unknown object id {k!r}") from None
        if oid not in by_id:
            raise PlanError(f"Unknown object id {oid}")
        parsed[oid] = v
    stack_ok = set()
    for k, v in (stacks or {}).items():
        try:
            oid = int(k)
        except (TypeError, ValueError):
            raise PlanError(f"Unknown object id {k!r}") from None
        if oid not in by_id:
            raise PlanError(f"Unknown object id {oid}")
        if v is True and not by_id[oid].get("stack"):
            raise PlanError(f"{by_id[oid]['name'][:1].upper()}{by_id[oid]['name'][1:]} isn't a stacking step")
        if v is True:
            stack_ok.add(oid)
    move, skip, leave = [], [], []
    for o in objects:
        decision = parsed.get(o["id"], o["default_decision"])
        name, level = o["name"], o["risk"]["level"]
        if decision not in o["allowed_decisions"]:
            if o["category"] == "container":
                why = "is a container"
            elif not o["target"]:
                why = "is not in your instruction"
            else:
                why = f"is {LEVEL_WORDS[level]} risk"
            allowed = " or ".join(repr(a) for a in o["allowed_decisions"])
            raise PlanError(f"{name[:1].upper()}{name[1:]} {why}: {decision!r} is not allowed; choose {allowed}")
        locked = len(o["allowed_decisions"]) == 1
        if locked:
            decided_by = "locked"
        elif level == "high" and decision == "careful":
            decided_by = "user_override"
        elif decision == o["default_decision"]:
            decided_by = "default"
        else:
            decided_by = "user"
        entry = {"object_id": o["id"], "name": name, "decision": decision, "decided_by": decided_by,
                 "default": o["default_decision"], "level": level}
        if decision in ("normal", "careful"):
            dest = o["destination"]
            table = isinstance(dest, dict)
            allow_stack = table and o["stack"] and o["id"] in stack_ok
            move.append({**entry, "destination": dest, "place": "table" if table else dest,
                         "target": {"relation": dest["relation"] if allow_stack or not o["stack"] else "next_to",
                                    "ref_id": dest["ref_id"], "ref_name": dest["ref_name"], "region": dest["region"],
                                    "xy_hint": None} if table else None,
                         "allow_stack": allow_stack, "stack_requested": bool(o["stack"]),
                         "destination_text": destination_text(dest, allow_stack if o["stack"] else None),
                         "handling": o["handling_by_decision"][decision],
                         "handling_text": o["handling_text"][decision]})
        elif decision == "skip":
            skip.append({**entry, "reasons": o["risk"]["reasons"]})
        else:
            leave.append({**entry, "why": "container" if o["category"] == "container" else "not in your instruction"})
    _inherit_skipped_refs(move, by_id)
    move = _refs_first(sorted(move, key=lambda m: (RUN_ORDER[m["level"]], m["object_id"])))
    # Plan-time spots, in run order: objects going into containers leave the desk, placed ones take their new spot.
    now = {o["id"]: f for o in objects if o["category"] != "container"
           for f in placement.footprints_from_spec({"objects": [o]})}
    for i, m in enumerate(move, 1):
        m["order"] = i
        o = by_id[m["object_id"]]
        if m["place"] == "table":
            m["target"]["xy_hint"] = xy = _resolve(m["target"], now, o, m["allow_stack"])
            dx, dy = xy[0] - o["xy"][0], xy[1] - o["xy"][1]
            fp = now[o["id"]]["footprint"]
            now[o["id"]] = {**now[o["id"]], "xy": xy, "footprint": [[fp[0][0] + dx, fp[0][1] + dy],
                                                                    [fp[1][0] + dx, fp[1][1] + dy]] if fp else None}
        else:
            now.pop(o["id"], None)
    return {"move": move, "skip": skip, "leave": leave}


def _inherit_skipped_refs(move, by_id):
    """A group member placed next to a target that is skipped (so it stays put) takes that target's destination
    instead: "everything to the back left corner" still goes there when the group's first member is a skipped phone."""
    moving = {m["object_id"] for m in move}
    for m in move:
        t, seen = m["target"], set()
        while t and t["ref_id"] is not None and by_id[t["ref_id"]]["target"] and t["ref_id"] not in moving \
                and t["ref_id"] not in seen and isinstance(by_id[t["ref_id"]]["destination"], dict):
            seen.add(t["ref_id"])
            d = by_id[t["ref_id"]]["destination"]
            t = {**t, "relation": "next_to" if d["relation"] == "on_top_of" else d["relation"], "ref_id": d["ref_id"],
                 "ref_name": d["ref_name"], "region": d["region"]}
        if t is not m["target"]:
            m["target"], m["allow_stack"], m["destination_text"] = t, False, destination_text(t)


def _refs_first(move):
    """Keep the run order, but a group member placed next to another moved object runs after it."""
    ids = {m["object_id"] for m in move}
    ref_of = {m["object_id"]: m["target"]["ref_id"] for m in move
              if m["target"] and m["target"]["ref_id"] in ids}
    out, done, pending = [], set(), list(move)
    while pending:
        i = next((k for k, m in enumerate(pending) if ref_of.get(m["object_id"]) in (None, *done)), 0)
        m = pending.pop(i)
        out.append(m)
        done.add(m["object_id"])
    return out


def _resolve(target, now, mover, allow_stack):
    """Plan-time xy_hint from placement.resolve with plan-time footprints; the local plan_spot only if it raises."""
    if target["region"] in placement.REGIONS or target["relation"] != "region":
        try:
            out = placement.resolve(target, list(now.values()), now.get(mover["id"], mover), allow_stack=allow_stack)
            return [_r(out["xy"][0]), _r(out["xy"][1])]
        except Exception:  # noqa: BLE001 - the plan must never fail on a placement bug
            pass
    rects = {k: _rect(v) for k, v in now.items()}
    return plan_spot(target, mover, rects)


def plan_recap(plan):
    """The Step 3 recap in the robot's voice -> {"move": [lines], "dont": [lines], "speech": str}."""
    def cap(s):
        return s[:1].upper() + s[1:]

    move, dont, say_move, say_dont = [], [], [], []
    for m in plan["move"]:
        override = m["decided_by"] == "user_override"
        where = m["destination_text"]
        stack_note = (", stacked: you confirmed" if m["allow_stack"]
                      else ", not stacked: stacking needs your OK" if m["stack_requested"] else "")
        move.append(f"{cap(m['name'])} -> {where} ({m['decision']}"
                    f"{', you overrode a High risk' if override else ''}{stack_note})")
        say_move.append(f"{m['order']}. {cap(m['name'])}, {'to ' if m['place'] != 'table' else ''}{where}"
                        f"{', stacked' if m['allow_stack'] else ''}"
                        f"{', carefully' if m['decision'] == 'careful' else ''}"
                        f"{', because you overrode a high risk' if override else ''}.")
    for s in plan["skip"]:
        tags = _tags(s["reasons"])
        if s["level"] == "never":
            dont.append(f"{cap(s['name'])}: Never ({tags}), the robot won't move it")
            say_dont.append(f"{cap(s['name'])}, never moved: {tags}.")
        elif s["decided_by"] == "default":
            dont.append(f"{cap(s['name'])}: {LEVEL_WORDS[s['level']]} risk ({tags}), skipped")
            say_dont.append(f"{cap(s['name'])}, skipped, {s['level']} risk: {tags}.")
        else:
            dont.append(f"{cap(s['name'])}: you chose to skip it")
            say_dont.append(f"{cap(s['name'])}, you chose to skip it.")
    for e in plan["leave"]:
        if e["why"] != "container":
            dont.append(f"{cap(e['name'])}: not in your instruction")
            say_dont.append(f"{cap(e['name'])}, not in your instruction.")

    n = len(move)
    speech = [f"I will move {n} item{'s' if n != 1 else ''}, in this order." if n else "I will not move anything."]
    speech += say_move
    if say_dont:
        speech += ["I will not move these:"] + say_dont
    return {"move": move, "dont": dont, "speech": " ".join(speech)}
