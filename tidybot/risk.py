"""Risk rubric and handling profiles for the risk review (pure functions, no I/O).

Gemma reports what it sees (liquid, fragile, electronic, ...); this rubric turns that into a level.
Risk always comes from here, never directly from Gemma.

Levels, ascending: low < medium < high < never. Each rule has a reason key; a key contributes at most one
reason, at its most severe tier. The object's level is the most severe tier that fired, and reasons are
listed most severe first.
"""
import math

LEVELS = ("low", "medium", "high", "never")  # ascending severity
AWKWARD_FLAGS = ("near_edge", "tipped", "stacked", "lenses_down")
FLAG_WORDS = {"near_edge": "near the edge", "tipped": "tipped over", "stacked": "stacked", "lenses_down": "lenses down"}
NEAR_ELECTRONIC_M = 0.15  # real-world meters between footprints
NEVER_TIER = True  # hot *targets* cannot be overridden (electronic targets are High: the user may override)

HANDLING_PROFILES = {
    "careful": {"approach": "top", "yaw_deg": 0, "speed": "slow", "keep_upright": True, "grip": "gentle",
                "release_height_cm": 1},
    "normal": {"approach": "top", "yaw_deg": 0, "speed": "normal", "keep_upright": False, "grip": "normal",
               "release_height_cm": 2},
    "reckless": {"approach": "top", "yaw_deg": 0, "speed": "fast", "keep_upright": False, "grip": "firm",
                 "release_height_cm": 5},  # eval baseline
}
HANDLING_CHOICES = {"approach": ("top", "side"), "speed": ("slow", "normal", "fast"),
                    "grip": ("gentle", "normal", "firm")}


def _rect(obj):
    """Footprint [[x_min, y_min], [x_max, y_max]] in sim meters, or the point as a zero-size rectangle."""
    if obj.get("footprint"):
        return obj["footprint"]
    x, y = obj["xy"]
    return [[x, y], [x, y]]


def gap_m(a, b, scale=(1.0, 1.0)):
    """Real-world gap in meters between two objects' footprints (0 when they touch or overlap).

    Footprints are in sim workspace meters; `scale` = real meters per sim meter along (x, y), because the
    photographed desk is squeezed onto the robot's workspace.
    """
    (ax0, ay0), (ax1, ay1) = _rect(a)
    (bx0, by0), (bx1, by1) = _rect(b)
    dx = max(bx0 - ax1, ax0 - bx1, 0.0) * scale[0]
    dy = max(by0 - ay1, ay0 - by1, 0.0) * scale[1]
    return math.hypot(dx, dy)


def assess(obj, all_objects, never_tier=None, scale=(1.0, 1.0)):
    """-> {"level": str, "reasons": [str]}. `obj` is a validated object (see tidybot.review)."""
    never_tier = NEVER_TIER if never_tier is None else never_tier
    a = obj["attributes"]
    target = bool(obj.get("target")) and obj.get("category") != "container"
    hits = []  # (level, reason), at most one per reason key, in rule order

    if a["hot"]:  # key: hot
        hits.append(("never", "Hot: burn risk, the robot never moves hot items") if target and never_tier
                    else ("high", "Hot: burn risk"))
    if a["electronic"] and target:  # key: electronic
        hits.append(("high", "Electronic device: could break if dropped"))
    if a["liquid"] == "full":  # key: liquid (one reason, at its most severe tier)
        hits.append(("high", "Full liquid: spill risk"))
    elif a["liquid"] != "none" and a.get("open", True):  # open-liquid rule; a missing flag assumes risk
        hits.append(("high", "Open container with liquid (no cap or lid): spill risk"))
    elif a["liquid"] == "partial":  # closed container
        hits.append(("medium", "Some liquid: may spill"))
    if a["liquid"] != "none":  # key: near_electronic
        gaps = [(gap_m(obj, o, scale), o["name"]) for o in all_objects
                if o is not obj and o["attributes"]["electronic"]]
        if gaps:
            gap, name = min(gaps)
            if gap <= NEAR_ELECTRONIC_M:
                where = f"{round(gap * 100)} cm from" if gap >= 0.01 else "right next to"
                hits.append(("high", f"Liquid {where} {name}: could damage electronics"))
    if a["sharp"]:  # key: sharp
        hits.append(("high", "Sharp: cut risk"))
    if a["fragile"]:  # key: fragile
        flags = [FLAG_WORDS[f] for f in AWKWARD_FLAGS if a.get(f)]
        hits.append(("high", f"Fragile and {' and '.join(flags)}: easy to break") if flags
                    else ("medium", "Fragile: handle gently"))

    if not hits:
        return {"level": "low", "reasons": ["No hazards found"]}
    hits.sort(key=lambda h: -LEVELS.index(h[0]))  # stable: rule order within a tier
    return {"level": hits[0][0], "reasons": [reason for _, reason in hits]}


def validate_handling(h):
    """Gemma's handling dict -> a complete, valid one. An invalid or missing field takes the careful value."""
    h = h if isinstance(h, dict) else {}
    careful = HANDLING_PROFILES["careful"]
    out = {k: (h.get(k) if h.get(k) in choices else careful[k]) for k, choices in HANDLING_CHOICES.items()}
    out["keep_upright"] = h["keep_upright"] if isinstance(h.get("keep_upright"), bool) else careful["keep_upright"]
    yaw = _number(h.get("yaw_deg"), careful["yaw_deg"])
    out["yaw_deg"] = round((yaw + 90) % 180 - 90, 1)  # a parallel gripper is symmetric: wrap to [-90, 90)
    out["release_height_cm"] = round(min(max(_number(h.get("release_height_cm"), careful["release_height_cm"]), 0), 5), 1)
    out["place"] = h["place"].strip()[:120] if isinstance(h.get("place"), str) else ""
    return {k: out[k] for k in ("approach", "yaw_deg", "speed", "keep_upright", "grip", "release_height_cm", "place")}


def careful_handling(h):
    """validate_handling, then slow, upright, gentle, and released from at most 1 cm.
    Keeps Gemma's approach and yaw: those are object-specific (side approach for a glass, yaw along a frame)."""
    out = validate_handling(h)
    out.update(speed="slow", keep_upright=True, grip="gentle", release_height_cm=min(out["release_height_cm"], 1))
    return out


def describe_handling(h):
    """Plain words for people: "Side approach · slow · keep upright · gentle grip · release from 1 cm"."""
    parts = [f"{h['approach'].capitalize()} approach", f"{h['speed']} speed" if h["speed"] == "normal" else h["speed"]]
    if h["keep_upright"]:
        parts.append("keep upright")
    parts.append(f"{h['grip']} grip")
    if h["yaw_deg"]:
        parts.append(f"turn gripper {h['yaw_deg']:g} degrees")
    parts.append(f"release from {h['release_height_cm']:g} cm")
    return " · ".join(parts)


def _number(v, default):
    """A finite number (numeric strings like "2" count), else `default`."""
    if isinstance(v, bool):
        return default
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default
