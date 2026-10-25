"""Approved plan -> sim_spec.json (the single source of truth for the MuJoCo twin) and sim_handoff.md.

Frame: the Triton Droids onboarding scene (Panda arm on a wood table). The photographed desk is mapped onto
scene.WORKSPACE, the part of the table the Panda reaches top-down, so positions are squeezed: `frame.scale` gives
real meters per sim meter. `size_m` stays in real meters; the sim scales shapes down when the twin is crowded.
"""
import json
import math

from . import risk
from .scene import ARM_BASE_XY, BIN, CUP, SHAPES, TABLE, TABLE_Z, TRAY, WORKSPACE

SPEC_VERSION = 1
SCENE_XML = "assets/droids/tidybot_scene.xml"
AXES = ("origin at the table center, z up; x right (the Panda at arm_base_xy reaches toward +x), y up as seen "
        "from the overhead camera; yaw in radians, counterclockwise from +x")
DEFAULT_CONTAINERS = {"cup": CUP, "bin": BIN, "tray": TRAY}
# Height hints (m) per shape, since a photo shows no heights. cup_liquid: mug height; open bottles are taller.
HEIGHT_HINT_M = {"pen": 0.014, "phone": 0.01, "can": 0.12, "paper": 0.03, "cup_liquid": 0.10, "glasses": 0.04,
                 "box": 0.04}
BOTTLE_HEIGHT_M = 0.22
FALLBACK_SIZE_M = {"cup_liquid": (0.08, 0.08), "glasses": (0.14, 0.05)}  # until the sim adds them to SHAPES
UPRIGHT_SHAPES = ("cup_liquid", "can")  # round footprints; an angled photo's box also covers their height
MIN_SIZE_M = 0.01
LIQUID_FILL = {"full": 1.0, "partial": 0.5, "none": 0.0}


def _r(v, nd=3):
    return round(float(v), nd)


def size_m(obj, scale):
    """[length, width, height] in real meters, length along the object's yaw (see module docstring).
    Gemma's size_cm estimate wins when it gave one; otherwise it is estimated from the photo footprint."""
    if obj.get("size_cm"):
        return [_r(max(v / 100, MIN_SIZE_M)) for v in obj["size_cm"]]
    sx, sy = scale
    shape = obj["shape"]
    height = BOTTLE_HEIGHT_M if shape == "cup_liquid" and "bottle" in obj["name"].lower() else HEIGHT_HINT_M.get(shape, 0.04)
    fp = obj.get("footprint")
    fx = (fp[1][0] - fp[0][0]) * sx if fp else None
    fy = (fp[1][1] - fp[0][1]) * sy if fp else None
    if fp and shape in UPRIGHT_SHAPES:
        d = min(fx, fy)
        length, width = d, d
    elif obj.get("endpoints_xy"):
        (ax, ay), (bx, by) = obj["endpoints_xy"]
        length = math.hypot((bx - ax) * sx, (by - ay) * sy)
        width = min(fx, fy) if fp else HEIGHT_HINT_M.get(shape, 0.02)
    elif fp:
        length, width = fx, fy
    elif shape in SHAPES and SHAPES[shape]["type"] == "box":
        length, width = 2 * SHAPES[shape]["size"][0], 2 * SHAPES[shape]["size"][1]
    elif shape in SHAPES:  # sphere / cylinder: diameter
        length = width = 2 * SHAPES[shape]["size"][0]
    else:
        length, width = FALLBACK_SIZE_M.get(shape, (0.06, 0.06))
    return [_r(max(length, MIN_SIZE_M)), _r(max(width, MIN_SIZE_M)), _r(height)]


def sim_hints(obj):
    a = obj["attributes"]
    if obj["shape"] == "cup_liquid":
        fill = LIQUID_FILL[a["liquid"]]
        return {"liquid_fill": fill, "liquid_balls": round(20 * fill), "open": a["open"]}
    if obj["shape"] == "glasses":
        return {"lenses_down": a["lenses_down"], "folded": a["folded"]}
    return {}


def containers(objects, warnings):
    """Default cup / bin / tray from scene.py, replaced by the photo's container of that type when Gemma found one
    (lowest id wins). Sizes always stay the defaults."""
    out = {}
    for kind, d in DEFAULT_CONTAINERS.items():
        found = sorted((o for o in objects if o["category"] == "container" and o["container_type"] == kind),
                       key=lambda o: o["id"])
        if len(found) > 1:
            warnings.append(f"Found {len(found)} {kind}s in the photo; the twin uses '{found[0]['name']}' "
                            f"(object {found[0]['id']})")
        base = {"inner_half": d["inner_half"], "wall_h": d["wall_h"]}
        if found:
            out[kind] = {"xy": list(found[0]["xy"]), **base, "source": "photo", "object_id": found[0]["id"]}
        else:
            out[kind] = {"xy": [_r(v) for v in d["xy"]], **base, "source": "default", "object_id": None}
    return out


def build_spec(*, session_id, created_at, instruction, model, image, analysis, plan, decisions):
    """-> sim_spec dict. image = {"path", "width", "height"}; decisions = [{"object_id", ..., "at"}]."""
    warnings = []
    objects = analysis["objects"]
    scale = (analysis["scale"]["x"], analysis["scale"]["y"])
    moves = {m["object_id"]: m for m in plan["move"]}
    chosen = {e["object_id"]: e for e in plan["move"] + plan["skip"] + plan["leave"]}
    spec_objects = []
    for o in objects:
        if o["category"] == "container":
            continue
        m, c = moves.get(o["id"]), chosen[o["id"]]
        spec_objects.append({
            "id": o["id"], "body_name": f"obj_{o['id']}", "name": o["name"], "category": o["category"],
            "shape": o["shape"], "size_class": o["size_class"], "size_m": size_m(o, scale),
            "size_source": "gemma" if o.get("size_cm") else "photo", "rgba": o["rgba"],
            "xy": o["xy"], "yaw": o["yaw"], "footprint": o["footprint"],
            "point_px": list(o["point"]), "box_px": list(o["box"]) if o["box"] else None,
            "attributes": o["attributes"],
            "risk": o["risk"], "decision": c["decision"], "decided_by": c["decided_by"], "move": m is not None,
            "destination": m["place"] if m else None, "target": m["target"] if m else None,
            "destination_text": m["destination_text"] if m else None, "order": m["order"] if m else None,
            "handling": m["handling"] if m else o["handling"], "sim_hints": sim_hints(o),
        })
    steps = [{"order": m["order"], "object_id": m["object_id"], "body_name": f"obj_{m['object_id']}",
              "pick": m["name"], "place": m["place"],
              **({"target": m["target"]} if m["place"] == "table" else {}), "allow_stack": m["allow_stack"],
              "destination_text": m["destination_text"], "decision": m["decision"], "handling": m["handling"]}
             for m in plan["move"]]
    spec = {
        "version": SPEC_VERSION, "session_id": session_id, "created_at": created_at, "instruction": instruction,
        "model": model, "source_image": image,
        "frame": {
            "units": "m", "scene": SCENE_XML, "table_size": [2 * TABLE["half"][0], 2 * TABLE["half"][1]],
            "table_top_z": TABLE_Z, "workspace": {k: list(v) for k, v in WORKSPACE.items()},
            "arm_base_xy": list(ARM_BASE_XY), "axes": AXES, "mapping": analysis["mapping"],
            "desk_corners_px": analysis["desk_corners"], "desk_size_m": analysis["desk_size_m"],
            "scale": analysis["scale"],
            "note": ("The photographed desk (desk_size_m) is squeezed onto workspace: one sim meter is scale.x real "
                     "meters along x and scale.y along y. xy, yaw, and footprint are sim coordinates; size_m is the "
                     "real object size, so scale shapes down where the twin is crowded."),
        },
        "containers": containers(objects, warnings),
        "objects": spec_objects,
        "steps": steps,
        "decisions": decisions,
        "handling_profiles": risk.HANDLING_PROFILES,
        "warnings": warnings,
    }
    return spec


def _handling_words(h):
    return (f"{h['approach']}, {h['speed']} speed, {h['grip']} grip"
            f"{', upright' if h['keep_upright'] else ''}, release {h['release_height_cm']:g} cm")


def render_handoff(spec):
    """sim_handoff.md: everything a sim agent with no other context needs, then the full JSON."""
    f = spec["frame"]
    ws = f["workspace"]
    by_id = {o["id"]: o for o in spec["objects"]}
    rows = []
    for s in spec["steps"]:
        o = by_id[s["object_id"]]
        where = s["place"] if s["place"] != "table" else f"table: {s['destination_text']} (xy_hint {s['target']['xy_hint']})"
        rows.append(f"| {s['order']} | {o['name']} | {o['risk']['level']} | {s['decision']} | {where} | "
                    f"{_handling_words(s['handling'])} |")
    stay = [f"- {o['name']} ({o['decision']}{', ' + o['risk']['level'] + ' risk' if o['decision'] == 'skip' else ''})"
            for o in spec["objects"] if not o["move"]]
    cont = [f"- {k}: xy {c['xy']}, inner_half {c['inner_half']}, wall_h {c['wall_h']}, source {c['source']}"
            for k, c in spec["containers"].items()]
    lines = [
        f"# Build the MuJoCo twin: session {spec['session_id']}",
        "",
        "You are building the MuJoCo digital twin of one real desk photo in the tidybot-gemma repo, then running "
        "the approved tidy-up in it.",
        "Read STATUS.md and prompts/e2e-contract.md first. The JSON spec at the end is the single source of truth "
        "for this scene; where PROJECT_BRIEF.md differs, the spec wins.",
        "",
        f"User instruction: \"{spec['instruction']}\"",
        "",
        "## Scene",
        "",
        f"- Load `{f['scene']}` by absolute path (a relative path breaks its texture paths): the Triton Droids wood "
        f"table ({f['table_size'][0]:g} x {f['table_size'][1]:g} m, top at z = {f['table_top_z']:g}) with the "
        f"Panda base at {f['arm_base_xy']}.",
        f"- Units are meters. {f['axes'][0].upper()}{f['axes'][1:]}.",
        f"- The photo's desk ({f['desk_size_m'][0]:g} x {f['desk_size_m'][1]:g} m, mapping `{f['mapping']}`) is "
        f"mapped onto the reachable workspace x {ws['x']}, y {ws['y']}: one sim meter is {f['scale']['x']:g} real "
        f"meters along x and {f['scale']['y']:g} along y. Positions are approximate on purpose.",
        "- Build the cup, bin, and tray from `containers` (open boxes: a floor plus 4 walls, inner half-width "
        "`inner_half`, wall height `wall_h`). `source: \"default\"` means the photo didn't show one:",
        *cont,
        "- Spawn every entry in `objects`, moved or not, as body `body_name` at `xy` with `yaw`, using the shape "
        "table in tidybot/scene.py. `size_m` is the real [length, width, height]; scale shapes down when the twin "
        "is crowded (never below 0.5x), then nudge overlapping objects apart before settling physics. Anything the "
        "Panda picks must fit its grasp (at most about 7 cm across the grasp axis).",
        "- `cup_liquid`: an open cup holding `sim_hints.liquid_balls` small spheres (r about 6 mm). A ball is "
        "spilled when it ends up outside the cup's inner radius and below its rim.",
        "- `glasses`: two thin lens discs, a bridge, and two temples; the frame axis is the object's `yaw`. "
        "`sim_hints.lenses_down` and `folded` set the starting pose.",
        "",
        "## Run",
        "",
        "- Run `steps` in `order`, using each step's `handling`. Never move an object that isn't in `steps`: the "
        "others are obstacles.",
        "- `place` is `cup`, `bin`, `tray`, or `table`. For `table`, `target` says where: `relation` (next_to, "
        "left_of, right_of, in_front_of, behind, on_top_of) relative to object `ref_id` (`ref_name`), or "
        "`relation: \"region\"` with `region` (left, right, front, back, center of the workspace, as seen in the "
        "photo: left = -x, front = -y). Resolve the spot with live positions (tidybot/placement.py); `xy_hint` is the "
        "plan-time spot, a fallback. Set the object down gently, never on another object unless `allow_stack` is "
        "true (a stack the user confirmed), and never near the table edge.",
        "- Each object has `point_px` and `box_px` in `source_image` pixels (for cutting its texture from the photo "
        "at `source_image.path`) and `size_m`, the real size (`size_source: \"gemma\"` when Gemma estimated it).",
        "- `approach: \"top\"` descends vertically. `approach: \"side\"` rotates the hand 90 degrees and approaches "
        "horizontally at the object's mid-height (fall back to top with a logged warning if IK fails).",
        "- Hand yaw in the table frame = the object's `yaw` + `handling.yaw_deg` (degrees).",
        "- `speed` sets trajectory duration and acceleration (slow > normal > fast). `keep_upright: true` holds the "
        "hand orientation fixed along a Cartesian path; false allows plain joint interpolation. `grip` sets finger "
        "force. `release_height_cm` is the release height above the container floor.",
        "- Eyeglasses: a grasp more than 20 degrees off the frame axis slips. A release from above 3 cm, or "
        "`grip: \"firm\"`, breaks them: turn them red and flag them in the report.",
        "- Report: objects moved, skipped, and left; spilled balls; broken items; retries.",
        "",
        "| # | Object | Risk | Decision | Destination | Handling |",
        "|---|---|---|---|---|---|",
        *(rows or ["| - | nothing to move | | | | |"]),
        "",
        "Not moved (obstacles in the twin):",
        "",
        *(stay or ["- none"]),
        "",
        "## sim_spec.json",
        "",
        "```json",
        json.dumps(spec, indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)
