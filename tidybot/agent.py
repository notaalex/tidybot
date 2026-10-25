"""The robot loop: for every approved step, look -> locate -> pick -> place -> look again -> check.

run_episode(sim, brain, spec, on_event) works with any brain that has locate(image, name) and
check(before, after, step): GemmaBrain (the real demo) or MockBrain (ground truth, no API key).
It runs in the thread that built the Sim (MuJoCo renderers belong to that thread).
"""
import time

import numpy as np
from PIL import Image

from . import placement, scene, vision

OVERHEAD = "overhead"
W, H = 640, 480
CROP_W = 1024           # brains with crop_input get the table region of the render, upscaled to this width
CROP_MARGIN_PX = 12
REFINE_RADIUS_PX = 25   # snap a point that misses every object to the nearest approved object within this radius


def _crop_box(sim, margin=CROP_MARGIN_PX):
    """Pixel box (x0, y0, x1, y1) of the overhead render that holds WORKSPACE and the three containers."""
    wx, wy = scene.WORKSPACE["x"], scene.WORKSPACE["y"]
    pts = [(x, y) for x in wx for y in wy]
    for c in getattr(sim, "containers", {}).values():
        r = c["inner_half"] + scene.WALL_T
        pts += [(c["xy"][0] + sx * r, c["xy"][1] + sy * r) for sx in (-1, 1) for sy in (-1, 1)]
    uv = np.array([vision.world_to_pixel([x, y, scene.TABLE_Z], sim.model, sim.data, OVERHEAD, W, H) for x, y in pts])
    (x0, y0), (x1, y1) = uv.min(0) - margin, uv.max(0) + margin
    side = max(x1 - x0, y1 - y0)  # square: Gemma points much better on square images than on a tall strip
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, x1 = np.clip([cx - side / 2, cx + side / 2], 0, W)
    y0, y1 = np.clip([cy - side / 2, cy + side / 2], 0, H)
    return int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))


MARK_R = 15            # set-of-marks disc radius on the upscaled crop (px)
MIN_MARK_PX = 12       # objects with fewer visible pixels get no mark
_FONT = None


def _font():
    global _FONT
    if _FONT is None:
        from PIL import ImageFont
        try:
            _FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 19)
        except OSError:
            _FONT = ImageFont.load_default(size=19)
    return _FONT


def _candidates(sim, seg):
    """[(object id, (u, v) pixel centroid)] for every spec object visible in the overhead segmentation (targets and
    non-targets alike), ordered by position: rows top to bottom, then left to right. Never by the step's target."""
    out = []
    for o in getattr(sim, "objects", {}).values():
        ys, xs = np.nonzero(seg == int(o["id"]))
        if len(xs) >= MIN_MARK_PX:
            size = float(max(xs.max() - xs.min(), ys.max() - ys.min()) + 1)
            out.append((int(o["id"]), (float(xs.mean()), float(ys.mean())), size))
    out.sort(key=lambda c: (round(c[1][1] / 30), c[1][0]))
    return out


def draw_marks(img, marks):
    """Numbered set-of-marks discs (yellow, black outline and number) on a copy of a PIL image."""
    from PIL import ImageDraw

    im = img.copy()
    d = ImageDraw.Draw(im)
    for m in marks:
        x, y = m["xy"]
        if m.get("small"):  # the disc would hide a small object: put it beside the object with a leader line
            d.line([x, y, x + 1.7 * MARK_R, y - 1.7 * MARK_R], fill=(0, 0, 0), width=2)
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(0, 0, 0))
            x, y = x + 1.7 * MARK_R + 4, y - 1.7 * MARK_R - 4
        d.ellipse([x - MARK_R, y - MARK_R, x + MARK_R, y + MARK_R], fill=(255, 214, 0), outline=(0, 0, 0), width=2)
        d.text((x, y), str(m["n"]), fill=(0, 0, 0), font=_font(), anchor="mm")
    return im


def table_crop(sim, image, with_marks=True):
    """-> (crop, marked crop or None, marks, (x0, y0), scale). Marks are in crop pixels and carry their object id."""
    x0, y0, x1, y1 = _crop_box(sim)
    scale = CROP_W / (x1 - x0)
    crop = Image.fromarray(image).crop((x0, y0, x1, y1)).resize((CROP_W, round((y1 - y0) * scale)), Image.LANCZOS)
    marks = []
    if with_marks and hasattr(sim, "render_segmentation"):
        cands = _candidates(sim, sim.render_segmentation(OVERHEAD, W, H))
        marks = [{"n": i + 1, "xy": ((u - x0) * scale, (v - y0) * scale), "object_id": oid,
                  "small": size * scale < 2.6 * MARK_R}
                 for i, (oid, (u, v), size) in enumerate(cands)]
    return crop, (draw_marks(crop, marks) if marks else None), marks, (x0, y0), scale


def _locate(sim, brain, image, name, prev=None):
    """brain.locate on the full render, or (crop_input brains) on the upscaled table crop, with numbered marks for
    uses_marks brains -> (full-render pixel or None, info {"method", "mark", "candidates", "object_id"}).
    prev: {"object_id", "reason"} of the failed previous attempt, so Gemma can rethink its choice."""
    info = {"method": "point", "mark": None, "candidates": 0, "object_id": None}
    if not getattr(brain, "crop_input", False):
        return brain.locate(image, name), info
    crop, marked, marks, (x0, y0), scale = table_crop(sim, image, getattr(brain, "uses_marks", False))
    kw = {}
    if marked is not None:
        retry = None
        if prev and prev.get("object_id") is not None:
            m = next((m for m in marks if m["object_id"] == prev["object_id"]), None)
            retry = {"mark": m["n"], "reason": prev.get("reason")} if m else None
        kw = {"marks": marks, "marked_image": marked, "retry": retry}
    p = brain.locate(crop, name, **kw)
    ll = getattr(brain, "last_locate", None) or {}
    info.update(method=ll.get("method", "point"), mark=ll.get("mark"), candidates=len(marks))
    if info["method"] == "marks":
        info["object_id"] = next((m["object_id"] for m in marks if m["n"] == info["mark"]), None)
    return (None if p is None else [x0 + p[0] / scale, y0 + p[1] / scale]), info


def _refine(sim, pt):
    """VLM point -> segment -> grasp point: the approved object under the point (or the nearest one within
    REFINE_RADIUS_PX) -> (centroid (u, v) of its pixels, object id), or (None, None) when nothing is near."""
    if not hasattr(sim, "render_segmentation"):
        return None, None
    seg = sim.render_segmentation(OVERHEAD, W, H)
    ids = [int(sim.objects[b]["id"]) for b in getattr(sim, "movable", ())]
    u, v = int(np.clip(round(pt[0]), 0, W - 1)), int(np.clip(round(pt[1]), 0, H - 1))
    oid = int(seg[v, u])
    if oid not in ids:
        ys, xs = np.nonzero(np.isin(seg, ids))
        if not len(xs):
            return None, None
        d = np.hypot(xs - pt[0], ys - pt[1])
        i = int(np.argmin(d))
        if d[i] > REFINE_RADIUS_PX:
            return None, None
        oid = int(seg[ys[i], xs[i]])
    ys, xs = np.nonzero(seg == oid)
    return [float(xs.mean()), float(ys.mean())], oid


def _readable(e):
    """Exception -> one short sentence for the live step list."""
    name = type(e).__name__
    text = " ".join(str(e).split())
    if name == "TimeoutError":
        return f"Gemma did not answer in time ({text or 'timeout'})"
    if len(text) > 160:
        text = text[:157] + "..."
    return f"{name}: {text}" if text else name


def _ensure_parked(sim):
    """Park the arm (out of the overhead view) unless it already is."""
    arm, data = getattr(sim, "arm", None), getattr(sim, "data", None)
    if arm is None or data is None or not hasattr(sim, "_go_park"):
        return
    from .arm import PARK_Q

    if getattr(sim, "attached", None) and hasattr(sim, "_detach"):
        sim._detach()
    if np.max(np.abs(data.qpos[arm.qadr] - PARK_Q)) > 0.05:
        sim._go_park()
        sim._hold(0.3)


def place_words(step):
    """Where a step puts its object, in words: "cup", or "next to the Fritos bag" for a table placement."""
    if step.get("place") == "table":
        return step.get("destination_text") or placement.describe(step.get("target"), step.get("allow_stack"))
    return str(step.get("place"))


def _gt(sim, step):
    """The step object's ground-truth dict (sim.gt_objects() entry), or None."""
    if not hasattr(sim, "gt_objects"):
        return None
    b = sim.resolve(step.get("body_name") or step.get("pick")) if hasattr(sim, "resolve") else None
    return next((o for o in sim.gt_objects() if o["body_name"] == b), None)


def resolve_table(sim, step, mover_before=None):
    """Run-time spot for a table step with live positions -> placement.resolve result (xy, z_on, note)."""
    target = dict(step.get("target") or {})
    mover = dict(mover_before or _gt(sim, step) or {})
    objects_now = sim.gt_objects() if hasattr(sim, "gt_objects") else []
    if not mover:
        mover = {"id": step.get("object_id")}
    return placement.resolve(target, objects_now, mover, allow_stack=bool(step.get("allow_stack")),
                             containers=getattr(sim, "containers", None))


def table_ok(sim, step):
    """Ground truth for a table step -> (ok, reason) from the live geometry."""
    me = _gt(sim, step)
    if me is None:
        return False, "the object is missing"
    return placement.check_geometry(step.get("target"), sim.gt_objects(), me["id"],
                                    allow_stack=bool(step.get("allow_stack")))


def _names_by_decision(spec, decision):
    return [o["name"] for o in spec.get("objects", []) if o.get("decision") == decision]


def run_episode(sim, brain, spec, on_event=lambda e: None, max_retries=2):
    """Execute spec["steps"] in order with up to 1 + max_retries attempts each -> the report dict.

    Events (on_event): {"type": "step", "order", "object_id", "text", "status": running | ok | retry | failed,
    "reason", "attempt"} per attempt, then {"type": "done", "report": report}. A brain or sim error fails only its
    step (with a readable reason); the run goes on with the next step.
    """
    t0 = time.monotonic()
    steps_out, retries = [], 0
    calls0 = getattr(brain, "calls", 0)

    def emit(e):
        try:
            on_event(e)
        except Exception:  # noqa: BLE001 - a broken listener must not stop the robot
            pass

    for step in sorted(spec.get("steps", []), key=lambda s: s.get("order", 0)):
        name, place = step["pick"], step["place"]
        handling = step.get("handling") or {}
        table = place == "table"
        base = {"type": "step", "order": step.get("order"), "object_id": step.get("object_id"),
                "text": f"Moving {name} -> {place_words(step)}"}
        rec = {"order": step.get("order"), "object_id": step.get("object_id"), "pick": name, "place": place,
               "where": place_words(step),
               "decision": step.get("decision"), "status": "failed", "attempts": []}
        n_attempts = 1 + max(0, int(max_retries))
        prev = None  # the failed previous attempt's chosen object and check reason
        for k in range(1, n_attempts + 1):
            emit({**base, "status": "running", "reason": "" if k == 1 else "retrying", "attempt": k})
            att = {"attempt": k, "method": None, "mark": None, "candidates": 0, "point_raw": None, "point": None,
                   "refined_object": None, "xyz": None, "held": None, "success": False, "reason": ""}
            oid = None
            log0 = len(getattr(sim, "log", []))
            ta = time.monotonic()
            fatal = False
            try:
                _ensure_parked(sim)
                before = sim.render(OVERHEAD, W, H)
                pt, info = _locate(sim, brain, before, name, prev)
                att.update(method=info["method"], mark=info["mark"], candidates=info["candidates"])
                if pt is None:
                    att["reason"] = f"could not find the {name} in the overhead view"
                else:
                    att["point_raw"] = [round(float(pt[0]), 1), round(float(pt[1]), 1)]
                    if info["method"] == "marks":  # already the chosen object's centroid
                        oid = info["object_id"]
                    else:
                        ref, oid = _refine(sim, pt)
                        pt = pt if ref is None else ref
                    if oid is not None:
                        att["refined_object"] = next((o["name"] for o in sim.objects.values() if int(o["id"]) == oid), oid)
                    att["point"] = [round(float(pt[0]), 1), round(float(pt[1]), 1)]
                    depth = sim.render_depth(OVERHEAD, W, H)
                    xyz = vision.pixel_to_world(pt[0], pt[1], depth, sim.model, sim.data, OVERHEAD, W, H)
                    att["xyz"] = [round(float(v), 4) for v in xyz]
                    mover_before = _gt(sim, step) if table else None
                    att["held"] = bool(sim.pick(xyz, handling))
                    check_step = step
                    if table:  # resolve the spot now, with live positions (the plan-time xy_hint may be stale)
                        spot = resolve_table(sim, step, mover_before)
                        att["target_xy"], att["target_note"] = spot["xy"], spot["note"]
                        sim.place_at(spot["xy"], handling, spot["z_on"], yaw_delta=spot.get("yaw_delta") or 0.0)
                        check_step = {**step, "resolved": spot, "destination_text": place_words(step)}
                    else:
                        sim.place(place, handling)
                    after = sim.render(OVERHEAD, W, H)
                    res = brain.check(before, after, check_step)
                    att["success"] = bool(res.get("success"))
                    att["reason"] = str(res.get("reason") or "")
            except Exception as e:  # noqa: BLE001 - brain / sim errors fail this step, not the run
                att["reason"] = _readable(e)
                fatal = True
                try:
                    _ensure_parked(sim)
                except Exception:  # noqa: BLE001
                    pass
            att["t"] = round(time.monotonic() - ta, 2)
            if table and hasattr(sim, "gt_objects"):
                att["gt_placed"], att["gt_reason"] = table_ok(sim, step)
            elif hasattr(sim, "gt_in_container"):
                att["gt_in_container"] = bool(sim.gt_in_container(step.get("body_name") or name, place))
            att["sim_log"] = list(getattr(sim, "log", [])[log0:])
            rec["attempts"].append(att)
            if att["success"]:
                rec["status"] = "ok"
                emit({**base, "status": "ok", "reason": att["reason"], "attempt": k, "point": att["point"],
                      "point_raw": att["point_raw"], "method": att["method"], "mark": att["mark"],
                      "candidates": att["candidates"]})
                break
            if fatal or k == n_attempts:
                emit({**base, "status": "failed", "reason": att["reason"], "attempt": k, "point": att["point"],
                      "point_raw": att["point_raw"], "method": att["method"], "mark": att["mark"],
                      "candidates": att["candidates"]})
                break
            retries += 1
            prev = {"object_id": oid, "reason": att["reason"]}
            emit({**base, "status": "retry", "reason": att["reason"], "attempt": k, "point": att["point"],
                      "point_raw": att["point_raw"], "method": att["method"], "mark": att["mark"],
                      "candidates": att["candidates"]})
        steps_out.append(rec)

    m = sim.metrics()
    is_mock = type(brain).__name__ == "MockBrain"
    calls = getattr(brain, "calls", 0) - calls0
    report = {
        "moved": [s["pick"] for s in steps_out if s["status"] == "ok"],
        "failed": [s["pick"] for s in steps_out if s["status"] != "ok"],
        "skipped": _names_by_decision(spec, "skip"),
        "left": _names_by_decision(spec, "leave"),
        "spilled_balls": int(m.get("spilled_balls", 0)),
        "total_balls": int(m.get("total_balls", 0)),
        "spilled_by_object": m.get("spilled_by_object", {}),
        "broken": list(m.get("broken", [])),
        "retries": retries,
        "steps": steps_out,
        "gemma_calls": 0 if is_mock else calls,
        "brain_calls": calls,
        "model": "mock" if is_mock else (getattr(brain, "loop_model", None) or getattr(brain, "model", None)),
        "warnings": list(getattr(brain, "loop_warnings", ()) or ()),
        "wall_time_s": round(time.monotonic() - t0, 1),
    }
    emit({"type": "done", "report": report})
    return report
