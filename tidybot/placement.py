"""Where to set an object down on the table: "next to the Fritos bag", "left side of the desk", "on top of X".

Pure Python (imports only tidybot.scene constants), so the web server resolves plan-time hints and the sim
loop resolves the same target again at run time with live positions.

    resolve(target, objects_now, mover, *, allow_stack=False) -> {"xy": [x, y], "z_on": float | None, "note": str}

target: {"relation": next_to | left_of | right_of | in_front_of | behind | on_top_of | region,
         "ref_id" (or "ref"): id of the reference object, "region": left | right | front | back | center,
         "xy_hint": optional fallback spot}
objects_now: every object on the table now. Each a dict with "id", "xy", and a footprint given by any of
    "half": [hx, hy] (+ "yaw"), "size" / "dims" / "size_m": [l, w, ...] (+ "yaw"), or
    "footprint": [[x0, y0], [x1, y1]] (axis-aligned box). Optional "top_z" (stacking height), "name".
mover: the moved object: a dict like the above (its "id" is skipped as an obstacle, its "xy" is where it is now),
    or just its size [l, w] / (l, w).

Directions are as seen in the photo and the overhead camera: left = -x, right = +x, front = -y, back = +y.
The result never overlaps another object or a container (unless stacking is allowed), stays inside the
reachable WORKSPACE, and keeps scene.EDGE_MARGIN_M from every table edge. It never fails: when the preferred
side is blocked it tries the other sides, then the nearest free spot, then the least crowded spot.
"""
import math

from .scene import CONTAINERS, EDGE_MARGIN_M, PLACE_GAP_M, TABLE, TABLE_Z, WALL_T, WORKSPACE

RELATIONS = ("next_to", "left_of", "right_of", "in_front_of", "behind", "on_top_of", "region")
REGIONS = ("left", "right", "front", "back", "center", "front_left", "front_right", "back_left", "back_right")
DIRS = {"left_of": (-1.0, 0.0), "right_of": (1.0, 0.0), "in_front_of": (0.0, -1.0), "behind": (0.0, 1.0)}
DIR_WORDS = {(-1.0, 0.0): "left of", (1.0, 0.0): "right of", (0.0, -1.0): "in front of", (0.0, 1.0): "behind"}
CLEARANCE = 0.010      # minimum gap to every other object and container (room for the open fingers)
WS_INSET = 0.025       # keep the whole footprint this far inside WORKSPACE (the photographed desk's edge)
NEAR_M = 0.06          # "next to": at most this gap between the footprints


def near_limit(ref_rect):
    """Largest gap that still counts as "next to" ref_rect (kept strict: a spot a bag-length away is not "next to")."""
    return NEAR_M
GRID_STEP = 0.01
DEFAULT_MOVER = (0.06, 0.04)


# ---------------------------------------------------------------- footprints
def _rect(o):
    """Object dict -> oriented rectangle (cx, cy, yaw, hx, hy), or None without a position."""
    xy = o.get("xy")
    if not xy or len(xy) < 2:
        fp = o.get("footprint")
        if not fp:
            return None
        xy = [(fp[0][0] + fp[1][0]) / 2, (fp[0][1] + fp[1][1]) / 2]
    cx, cy = float(xy[0]), float(xy[1])
    yaw = float(o.get("yaw") or 0.0)
    if o.get("half"):
        hx, hy = float(o["half"][0]), float(o["half"][1])
    elif o.get("footprint"):
        (x0, y0), (x1, y1) = o["footprint"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hx, hy, yaw = abs(x1 - x0) / 2, abs(y1 - y0) / 2, 0.0
    else:
        size = o.get("size") or o.get("dims") or o.get("size_m") or DEFAULT_MOVER
        hx, hy = float(size[0]) / 2, float(size[1]) / 2
    return cx, cy, yaw, max(hx, 0.003), max(hy, 0.003)


def _aabb_half(r):
    _, _, yaw, hx, hy = r
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return hx * c + hy * s, hx * s + hy * c


def _penetration(a, b, gap):
    """How deep rectangles a and b intrude into each other's gap-inflated space (0 = at least gap apart). SAT."""
    ax, ay, ayaw, ahx, ahy = a
    bx, by, byaw, bhx, bhy = b
    ua, va = (math.cos(ayaw), math.sin(ayaw)), (-math.sin(ayaw), math.cos(ayaw))
    ub, vb = (math.cos(byaw), math.sin(byaw)), (-math.sin(byaw), math.cos(byaw))
    d = (bx - ax, by - ay)
    best = None
    for axis in (ua, va, ub, vb):
        ra = ahx * abs(ua[0] * axis[0] + ua[1] * axis[1]) + ahy * abs(va[0] * axis[0] + va[1] * axis[1])
        rb = bhx * abs(ub[0] * axis[0] + ub[1] * axis[1]) + bhy * abs(vb[0] * axis[0] + vb[1] * axis[1])
        pen = ra + rb + gap - abs(d[0] * axis[0] + d[1] * axis[1])
        if pen <= 0:
            return 0.0
        best = pen if best is None else min(best, pen)
    return best


def _bounds(mh):
    """(x_lo, x_hi, y_lo, y_hi) for the mover's center: inside WORKSPACE and EDGE_MARGIN_M from the table edges."""
    tx, ty = TABLE["half"]
    (wx0, wx1), (wy0, wy1) = WORKSPACE["x"], WORKSPACE["y"]
    x_lo = max(wx0 + WS_INSET, -tx + EDGE_MARGIN_M) + mh[0]
    x_hi = min(wx1 - WS_INSET, tx - EDGE_MARGIN_M) - mh[0]
    y_lo = max(wy0 + WS_INSET, -ty + EDGE_MARGIN_M) + mh[1]
    y_hi = min(wy1 - WS_INSET, ty - EDGE_MARGIN_M) - mh[1]
    if x_lo > x_hi:
        x_lo = x_hi = (x_lo + x_hi) / 2
    if y_lo > y_hi:
        y_lo = y_hi = (y_lo + y_hi) / 2
    return x_lo, x_hi, y_lo, y_hi


def _container_rects(containers):
    out = []
    for c in (containers or {}).values():
        h = float(c.get("inner_half", 0.05)) + WALL_T
        out.append((float(c["xy"][0]), float(c["xy"][1]), 0.0, h, h))
    return out


class _Scene:
    def __init__(self, objects_now, mover, containers, skip_ids=()):
        if isinstance(mover, dict):
            self.mover_id = mover.get("id")
            r = _rect({**mover, "xy": mover.get("xy") or [0.0, 0.0]})
            self.mover_xy = [float(v) for v in mover["xy"][:2]] if mover.get("xy") else None
            self.mover_yaw = r[2]
            self.mh = _aabb_half(r)
        else:
            size = mover if mover else DEFAULT_MOVER
            self.mover_id, self.mover_xy, self.mover_yaw = None, None, 0.0
            self.mh = (float(size[0]) / 2, float(size[1]) / 2)
        self.objects = {}
        self.obstacles = []
        for o in objects_now or []:
            oid = o.get("id")
            r = _rect(o)
            if r is None:
                continue
            self.objects[str(oid)] = (o, r)
            if self.mover_id is not None and str(oid) == str(self.mover_id):
                continue
            if o.get("container") or o.get("held"):  # already in a container / in the hand: not on the table
                continue
            if str(oid) in {str(s) for s in skip_ids}:
                continue
            self.obstacles.append(r)
        self.obstacles += _container_rects(containers)
        self.bounds = _bounds(self.mh)

    def rotated(self):
        """The same scene with the mover turned 90 degrees."""
        import copy

        r = copy.copy(self)
        r.mh = (self.mh[1], self.mh[0])
        r.bounds = _bounds(r.mh)
        return r

    def clamp(self, x, y):
        x_lo, x_hi, y_lo, y_hi = self.bounds
        return min(max(x, x_lo), x_hi), min(max(y, y_lo), y_hi)

    def inside(self, x, y):
        x_lo, x_hi, y_lo, y_hi = self.bounds
        return x_lo - 1e-9 <= x <= x_hi + 1e-9 and y_lo - 1e-9 <= y <= y_hi + 1e-9

    def cost(self, x, y):
        """Total intrusion into other objects' clearance at (x, y) (0 = free)."""
        me = (x, y, 0.0, self.mh[0], self.mh[1])
        return sum(_penetration(me, r, CLEARANCE) for r in self.obstacles)

    def free(self, x, y):
        return self.inside(x, y) and self.cost(x, y) <= 1e-9

    def grid(self):
        x_lo, x_hi, y_lo, y_hi = self.bounds
        nx = max(1, int((x_hi - x_lo) / GRID_STEP) + 1)
        ny = max(1, int((y_hi - y_lo) / GRID_STEP) + 1)
        for i in range(nx + 1):
            for j in range(ny + 1):
                yield x_lo + (x_hi - x_lo) * i / nx, y_lo + (y_hi - y_lo) * j / ny

    def nearest_free(self, x, y, within=None):
        """Free grid spot closest to (x, y) (optionally inside within=(x0, x1, y0, y1)); else the least crowded one."""
        best_free, best_any = None, None
        for gx, gy in self.grid():
            if within and not (within[0] <= gx <= within[1] and within[2] <= gy <= within[3]):
                continue
            d = math.hypot(gx - x, gy - y)
            c = self.cost(gx, gy)
            if c <= 1e-9:
                if best_free is None or d < best_free[0]:
                    best_free = (d, gx, gy)
            elif best_any is None or (c, d) < best_any[0]:
                best_any = ((c, d), gx, gy)
        if best_free:
            return best_free[1], best_free[2], True
        if best_any:
            return best_any[1], best_any[2], False
        cx, cy = self.clamp(x, y)
        return cx, cy, False


def _out(x, y, note, z_on=None, yaw_delta=0.0):
    """yaw_delta: turn the object by this much (radians, about z) before setting it down (0 or pi/2)."""
    return {"xy": [round(float(x), 4), round(float(y), 4)], "z_on": None if z_on is None else round(float(z_on), 4),
            "note": note, "yaw_delta": round(float(yaw_delta), 4)}


def _ref_name(target, o):
    return (o or {}).get("name") or target.get("ref_name") or f"object {target.get('ref_id', target.get('ref'))}"


def _beside(sc, ref_rect, direction, slide_frac=(0.0, 0.35, -0.35, 0.7, -0.7, 1.0, -1.0), gap=PLACE_GAP_M):
    """Candidate spots beside ref_rect in a world direction, sliding along the ref's side when blocked.
    -> the first free one, or None."""
    rhx, rhy = _aabb_half(ref_rect)
    dx, dy = direction
    along = rhx * abs(dx) + rhy * abs(dy) + gap + sc.mh[0] * abs(dx) + sc.mh[1] * abs(dy)
    side = rhy if dx else rhx  # half length of the ref's side we slide along
    for f in slide_frac:
        x = ref_rect[0] + dx * along + (0.0 if dx == 0 else 0.0) + (f * side if dy else 0.0)
        y = ref_rect[1] + dy * along + (f * side if dx else 0.0)
        if sc.free(x, y):
            return x, y
    return None


def region_box(region):
    """(x0, x1, y0, y1) of a desk region inside WORKSPACE (as seen in the photo: left = -x, front = -y)."""
    (wx0, wx1), (wy0, wy1) = WORKSPACE["x"], WORKSPACE["y"]
    w, d = wx1 - wx0, wy1 - wy0
    xs = {"left": (wx0, wx0 + 0.45 * w), "right": (wx1 - 0.45 * w, wx1), None: (wx0, wx1)}
    ys = {"front": (wy0, wy0 + 0.45 * d), "back": (wy1 - 0.45 * d, wy1), None: (wy0, wy1)}
    if region == "center":
        return wx0 + w / 4, wx1 - w / 4, wy0 + d / 4, wy1 - d / 4
    parts = str(region).split("_")
    fb = next((q for q in parts if q in ("front", "back")), None)
    lr = next((q for q in parts if q in ("left", "right")), None)
    if fb is None and lr is None:
        return region_box("center")
    if lr is None or fb is None:  # a side: its third of the desk
        xs = {"left": (wx0, wx0 + w / 3), "right": (wx1 - w / 3, wx1), None: (wx0, wx1)}
        ys = {"front": (wy0, wy0 + d / 3), "back": (wy1 - d / 3, wy1), None: (wy0, wy1)}
    return (*xs[lr], *ys[fb])


def _near_free(sc, rr, rel, prefer):
    """Free grid spot with a footprint gap to rr inside the "next to" band (closest to PLACE_GAP_M; ties: nearest to
    prefer), on the rel side when rel is a direction -> (x, y) or None."""
    best = None
    rmax = max(_aabb_half(rr))
    for gx, gy in sc.grid():
        me = (gx, gy, 0.0, sc.mh[0], sc.mh[1])
        gap = _separation(me, rr)
        if gap < 0.5 * PLACE_GAP_M or gap > near_limit(rr):
            continue
        if rel in DIRS:
            ux, uy = DIRS[rel]
            dx, dy = gx - rr[0], gy - rr[1]
            along, across = dx * ux + dy * uy, abs(dx * uy - dy * ux)
            if along <= 0 or across > along + rmax:
                continue
        if not sc.free(gx, gy):
            continue
        score = abs(gap - PLACE_GAP_M) + 0.1 * (math.dist((gx, gy), prefer) if prefer else 0.0)
        if best is None or score < best[0]:
            best = (score, gx, gy)
    return None if best is None else (best[1], best[2])


def _region_anchor(region, sc):
    """Where a region fills from: its outer corner or side (so several objects pack in one after another),
    clamped to the allowed area; the middle for center."""
    x0, x1, y0, y1 = region_box(region)
    parts = str(region).split("_")
    ax = x0 if "left" in parts else x1 if "right" in parts else (x0 + x1) / 2
    ay = y0 if "front" in parts else y1 if "back" in parts else (y0 + y1) / 2
    return sc.clamp(ax, ay)


def region_words(region):
    if region == "center":
        return "the center of the desk"
    if "_" in str(region):
        a, b = str(region).split("_", 1)
        return f"the {a} {b} corner of the desk"
    return f"the {region} side of the desk"


def describe(target, allow_stack=False):
    """Target -> words for the step list and the check prompt, e.g. "next to the Fritos bag"."""
    t = target or {}
    rel = t.get("relation")
    if rel == "region" or (rel is None and t.get("region")):
        return "to " + region_words(t.get("region") or "center")
    ref = t.get("ref_name") or "the other object"
    ref = ref if ref.startswith("the ") else f"the {ref}"
    words = {"next_to": "next to", "left_of": "to the left of", "right_of": "to the right of",
             "in_front_of": "in front of", "behind": "behind"}
    if rel == "on_top_of":
        return f"on top of {ref}" if allow_stack else f"next to {ref}"
    return f"{words.get(rel, 'next to')} {ref}"


def resolve(target, objects_now, mover, *, allow_stack=False, containers=None):
    """Target + current footprints + the mover -> {"xy": [x, y], "z_on": float | None, "note": str}. Never raises
    for bad input: an unknown relation or ref falls back to xy_hint, then to the nearest free spot."""
    target = dict(target or {})
    containers = CONTAINERS if containers is None else containers
    rel = target.get("relation") if target.get("relation") in RELATIONS else None
    ref_id = target.get("ref_id", target.get("ref"))
    sc = _Scene(objects_now, mover, containers)
    ref = sc.objects.get(str(ref_id)) if ref_id is not None else None
    hint = target.get("xy_hint")

    if rel == "region" or (rel is None and target.get("region")):
        region = target.get("region") if target.get("region") in REGIONS else "center"
        box = region_box(region)
        ax, ay = _region_anchor(region, sc)
        x, y, ok = sc.nearest_free(ax, ay, within=box)
        if ok:
            return _out(x, y, region_words(region))
        x, y, ok = sc.nearest_free(ax, ay)
        return _out(x, y, f"{region_words(region)} is full: nearest free spot" if ok
                    else f"{region_words(region)} is full: least crowded spot")

    if ref is None:
        if rel is not None and rel != "region":
            why = f"reference object {ref_id!r} not found"
        else:
            why = f"unknown relation {target.get('relation')!r}"
        if hint and len(hint) >= 2:
            x, y, ok = sc.nearest_free(float(hint[0]), float(hint[1]))
            return _out(x, y, f"{why}: nearest free spot to the plan-time hint")
        cx, cy = (WORKSPACE["x"][0] + WORKSPACE["x"][1]) / 2, (WORKSPACE["y"][0] + WORKSPACE["y"][1]) / 2
        x, y, ok = sc.nearest_free(cx, cy)
        return _out(x, y, f"{why}: free spot near the desk center")

    o, rr = ref
    name = _ref_name(target, o)
    if rel == "on_top_of" and allow_stack:
        top = o.get("top_z")
        if top is None:
            h = (o.get("size") or o.get("dims") or o.get("size_m") or [0, 0, 0.02])
            top = TABLE_Z + (float(h[2]) if len(h) > 2 else 0.02)
        return _out(rr[0], rr[1], f"on top of the {name} (stack confirmed)", z_on=float(top))

    sc = _Scene(objects_now, mover, containers)  # the ref stays an obstacle for next_to and the directions
    if rel in DIRS:
        first = [DIRS[rel]]
    else:
        first = []
    sides = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
    rhx, rhy = _aabb_half(rr)

    def ideal(d):
        along = rhx * abs(d[0]) + rhy * abs(d[1]) + PLACE_GAP_M + sc.mh[0] * abs(d[0]) + sc.mh[1] * abs(d[1])
        return rr[0] + d[0] * along, rr[1] + d[1] * along

    if sc.mover_xy is not None:  # next_to: the free side closest to where the mover is now
        rest = sorted(sides, key=lambda d: math.dist(ideal(d), sc.mover_xy))
    else:
        rest = sorted(sides, key=lambda d: (abs(d[1]), d[0]))  # left / right before front / back
    order = first + [d for d in rest if d not in first]
    # crowded desks: the mover turned 90 degrees, then a smaller gap, before giving up on "right beside the ref"
    tries = [(PLACE_GAP_M, False), (PLACE_GAP_M, True), (0.011, False), (0.011, True)]
    for gap, rot in tries:
        scn = sc.rotated() if rot else sc
        for i, d in enumerate(order):
            spot = _beside(scn, rr, d, gap=gap)
            if spot is None:
                continue
            word = DIR_WORDS[d]
            if rel == "on_top_of":
                note = f"{word} the {name} (stacking not confirmed, placed beside it)"
            elif rel in DIRS and i > 0:
                note = f"{word} the {name} ({DIR_WORDS[DIRS[rel]]} was blocked)"
            elif rel in DIRS:
                note = f"{word} the {name}"
            else:
                note = f"next to the {name}, {word} it"
            return _out(spot[0], spot[1], note + (" (turned 90 degrees to fit)" if rot else ""),
                        yaw_delta=math.pi / 2 if rot else 0.0)
    # crowded desk: any free spot whose gap to the ref is in the "next to" band, on the requested side if possible
    near, rot = None, False
    for rel_try in ([rel, None] if rel in DIRS else [rel]):
        for rot in (False, True):
            near = _near_free(sc.rotated() if rot else sc, rr, rel_try, sc.mover_xy)
            if near is not None:
                break
        if near is not None:
            break
    if near is not None:
        dx, dy = near[0] - rr[0], near[1] - rr[1]
        d = max(DIR_WORDS, key=lambda u: u[0] * dx + u[1] * dy)
        note = f"next to the {name}, {DIR_WORDS[d]} it"
        if rel in DIRS and d != DIRS[rel]:
            note = f"{DIR_WORDS[d]} the {name} ({DIR_WORDS[DIRS[rel]]} was blocked)"
        elif rel == "on_top_of":
            note = f"{DIR_WORDS[d]} the {name} (stacking not confirmed, placed beside it)"
        return _out(near[0], near[1], note + (" (turned 90 degrees to fit)" if rot else ""),
                    yaw_delta=math.pi / 2 if rot else 0.0)
    x0, y0 = ideal(order[0])
    x, y, ok = sc.nearest_free(x0, y0)
    if ok:
        return _out(x, y, f"near the {name} (every side was blocked: nearest free spot)")
    return _out(x, y, f"no free spot near the {name}: least crowded spot")


def _separation(a, b):
    """Gap between two rectangles (SAT lower bound; exact for axis-aligned ones). Negative = they overlap."""
    ax, ay, ayaw, ahx, ahy = a
    bx, by, byaw, bhx, bhy = b
    ua, va = (math.cos(ayaw), math.sin(ayaw)), (-math.sin(ayaw), math.cos(ayaw))
    ub, vb = (math.cos(byaw), math.sin(byaw)), (-math.sin(byaw), math.cos(byaw))
    d = (bx - ax, by - ay)
    best = -1e9
    for axis in (ua, va, ub, vb):
        ra = ahx * abs(ua[0] * axis[0] + ua[1] * axis[1]) + ahy * abs(va[0] * axis[0] + va[1] * axis[1])
        rb = bhx * abs(ub[0] * axis[0] + ub[1] * axis[1]) + bhy * abs(vb[0] * axis[0] + vb[1] * axis[1])
        best = max(best, abs(d[0] * axis[0] + d[1] * axis[1]) - ra - rb)
    return best


def check_geometry(target, objects_now, mover_id, *, allow_stack=False, table_z=TABLE_Z):
    """Ground-truth check of a table placement -> (ok, reason). objects_now as for resolve, plus "bottom_z" /
    "top_z" when known. ok: the mover rests on the table (or on the ref when stacking is allowed), overlaps
    nothing, keeps EDGE_MARGIN_M from the table edges, and is where the target asked (next_to: gap below
    near_limit(ref) on any side; directions: on that side; region: center inside the region)."""
    target = target or {}
    objs = {str(o.get("id")): o for o in objects_now or []}
    me = objs.get(str(mover_id))
    if me is None:
        return False, "the object is missing"
    if me.get("held"):
        return False, "the object is still in the gripper"
    if me.get("container"):
        return False, f"the object is in the {me['container']}, not on the table"
    r = _rect(me)
    words = describe(target, allow_stack)
    tx, ty = TABLE["half"]
    hx, hy = _aabb_half(r)
    if abs(r[0]) + hx > tx - EDGE_MARGIN_M + 1e-3 or abs(r[1]) + hy > ty - EDGE_MARGIN_M + 1e-3:
        return False, "the object is too close to the table edge"
    rel = target.get("relation")
    ref = objs.get(str(target.get("ref_id", target.get("ref"))))
    stacking = rel == "on_top_of" and allow_stack and ref is not None
    bottom = me.get("bottom_z")
    if not stacking and bottom is not None and bottom > table_z + 0.012:
        return False, "the object lies on top of another object"
    for k, o in objs.items():
        if k == str(mover_id) or o.get("container") or o.get("held") or (stacking and o is ref):
            continue
        ro = _rect(o)
        if ro is not None and _separation(r, ro) < -0.004:
            return False, f"the object overlaps the {o.get('name', 'object ' + k)}"
    if rel == "region" or (rel is None and target.get("region")):
        x0, x1, y0, y1 = region_box(target.get("region") or "center")
        m = 0.03
        if not (x0 - m <= r[0] <= x1 + m and y0 - m <= r[1] <= y1 + m):
            return False, f"the object is not in {region_words(target.get('region') or 'center')}"
        return True, f"the object is in {region_words(target.get('region') or 'center')}"
    if ref is None:
        return True, "the object is on the table (no reference object to compare with)"
    rr = _rect(ref)
    if stacking:
        inside = abs(r[0] - rr[0]) <= _aabb_half(rr)[0] and abs(r[1] - rr[1]) <= _aabb_half(rr)[1]
        if not inside or (bottom is not None and ref.get("top_z") is not None and bottom < ref["top_z"] - 0.01):
            return False, f"the object is not on top of the {ref.get('name', 'reference')}"
        return True, f"the object is {words}"
    gap = _separation(r, rr)
    if gap > near_limit(rr):
        return False, f"the object is {gap * 100:.0f} cm from the {ref.get('name', 'reference')}, not {words}"
    dx, dy = r[0] - rr[0], r[1] - rr[1]
    if rel in DIRS:
        ux, uy = DIRS[rel]
        along, across = dx * ux + dy * uy, abs(dx * uy - dy * ux)
        if along <= 0 or across > along + max(_aabb_half(rr)):
            return False, f"the object is near the {ref.get('name', 'reference')} but not {words}"
    return True, f"the object is {words} ({max(gap, 0) * 100:.0f} cm gap)"


def footprints_from_spec(spec):
    """Plan-time objects_now from a sim spec's objects (their photo footprints in workspace meters)."""
    return [{"id": o.get("id"), "name": o.get("name"), "xy": o.get("xy"), "yaw": o.get("yaw"),
             "footprint": o.get("footprint"), "size_m": o.get("size_m")} for o in spec.get("objects", [])]


def _self_check():
    objs = [{"id": 1, "name": "Fritos bag", "xy": [0.0, 0.0], "size": [0.08, 0.06]},
            {"id": 2, "name": "Ruffles bag", "xy": [0.15, 0.15], "size": [0.08, 0.06]},
            {"id": 3, "name": "phone", "xy": [-0.12, 0.0], "size": [0.04, 0.08]}]
    mover = objs[1]
    r = resolve({"relation": "next_to", "ref_id": 1}, objs, mover)
    x, y = r["xy"]
    assert r["z_on"] is None
    me = (x, y, 0.0, 0.04, 0.03)
    for o in objs[:1] + objs[2:]:
        assert _penetration(me, _rect(o), CLEARANCE - 1e-6) == 0.0, (r, o)
    assert math.hypot(x, y) < 0.12, r  # beside the Fritos bag, not far away
    r = resolve({"relation": "left_of", "ref_id": 1}, objs, mover)  # left is blocked by the phone
    assert "blocked" in r["note"] and _Scene(objs, mover, CONTAINERS).free(*r["xy"]), r
    r = resolve({"relation": "on_top_of", "ref_id": 1}, objs, mover, allow_stack=True)
    assert r["xy"] == [0.0, 0.0] and r["z_on"] is not None, r
    r = resolve({"relation": "on_top_of", "ref_id": 1}, objs, mover)
    assert r["z_on"] is None and r["xy"] != [0.0, 0.0], r
    r = resolve({"relation": "region", "region": "left"}, objs, mover)
    assert r["xy"][0] < WORKSPACE["x"][0] + (WORKSPACE["x"][1] - WORKSPACE["x"][0]) / 3 + 0.04, r
    r = resolve({"relation": "next_to", "ref_id": 99}, objs, mover)  # unknown ref: never fails
    assert len(r["xy"]) == 2
    tx, ty = TABLE["half"]
    for t in ({"relation": "region", "region": "back"}, {"relation": "behind", "ref_id": 1}):
        x, y = resolve(t, objs, mover)["xy"]
        assert abs(x) + 0.04 <= tx - EDGE_MARGIN_M and abs(y) + 0.04 <= ty - EDGE_MARGIN_M
    return True


if __name__ == "__main__":
    print("placement self-check:", "PASS" if _self_check() else "FAIL")
