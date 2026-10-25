"""Gemma's raw scene analysis -> validated objects with sim positions, risk, and decisions; choices -> plan.

Deterministic and HTTP-free: the server and scripts/test_risk.py call it directly.

Coordinates: Gemma's points are normalized with the stored photo's real size (brain.normalize_point), then mapped
through the desk quadrilateral onto the robot's workspace (scene.WORKSPACE) with real2sim.table_homography.
The photographed desk is much bigger than the workspace, so real-world distances use `scale`
(real meters per sim meter, from Gemma's desk_size_m estimate).
"""
import math
import re
from typing import Literal, Optional

from pydantic import BaseModel

from . import risk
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
    destination: Optional[Literal["cup", "bin", "tray"]]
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
    out = {"liquid": _choice(src.get("liquid"), LIQUIDS, "partial", "liquid", label, warn)}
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
    destination = (_choice(o.get("destination"), CONTAINER_TYPES, "tray", "destination", label, warn)
                   if target else None)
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
        "target": target, "destination": destination, "attributes": attributes,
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


def build_plan(objects, choices):
    """objects (from build_analysis) + {object_id: decision} -> {"move", "skip", "leave"}.

    Missing choices take the default; a disallowed choice raises PlanError naming the object.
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
            move.append({**entry, "destination": o["destination"],
                         "handling": o["handling_by_decision"][decision],
                         "handling_text": o["handling_text"][decision]})
        elif decision == "skip":
            skip.append({**entry, "reasons": o["risk"]["reasons"]})
        else:
            leave.append({**entry, "why": "container" if o["category"] == "container" else "not in your instruction"})
    move.sort(key=lambda m: (RUN_ORDER[m["level"]], m["object_id"]))
    for i, m in enumerate(move, 1):
        m["order"] = i
    return {"move": move, "skip": skip, "leave": leave}


def plan_recap(plan):
    """The Step 3 recap in the robot's voice -> {"move": [lines], "dont": [lines], "speech": str}."""
    def cap(s):
        return s[:1].upper() + s[1:]

    move, dont, say_move, say_dont = [], [], [], []
    for m in plan["move"]:
        override = m["decided_by"] == "user_override"
        move.append(f"{cap(m['name'])} -> {m['destination']} ({m['decision']}"
                    f"{', you overrode a High risk' if override else ''})")
        say_move.append(f"{m['order']}. {cap(m['name'])}, to the {m['destination']}"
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
