"""Checkpoint for the MuJoCo twin and the robot loop (no AI, about 3 minutes).

1. fixtures/sim_spec_example.json -> twin renders (overhead + fixed PNGs), every spec object is present,
   on the table, and inside the overhead image.
2. Careful handling moves the full glass of water to the tray with 0 spilled balls.
   The reckless profile is run too; its spill count is printed, not asserted.
3. run_episode with MockBrain and slip_prob=0.2 (a seed whose first pick slips) finishes with at least one
   retry, and every step that did not fail has its object in its container. A GIF is saved.

Usage:  python scripts/test_sim.py
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_agent import save_gif  # noqa: E402
from tidybot import scene, vision  # noqa: E402
from tidybot.agent import run_episode  # noqa: E402
from tidybot.brain import MockBrain  # noqa: E402
from tidybot.sim import Sim  # noqa: E402

SPEC = json.loads((ROOT / "fixtures" / "sim_spec_example.json").read_text())
OUT = ROOT / "outputs" / "test_sim"
OUT.mkdir(parents=True, exist_ok=True)
FULL_CUP = "glass of water"
EPISODE_STEPS = ("silver foil wrapper", "blue Doritos bag")  # a short plan keeps the test quick
EPISODE_SEED = 3  # np.random.default_rng(3).random() < 0.2: the first pick slips, so a retry must happen


def check(ok, msg):
    print(f"[{'ok' if ok else 'FAIL'}] {msg}")
    return bool(ok)


def test_render():
    sim = Sim.from_spec(SPEC, slip_prob=0.0, seed=0)
    try:
        ov = sim.render("overhead")
        Image.fromarray(ov).save(OUT / "overhead.png")
        Image.fromarray(sim.render("fixed")).save(OUT / "fixed.png")
        gt = {o["id"]: o for o in sim.gt_objects()}
        ok = check(set(gt) == {o["id"] for o in SPEC["objects"]},
                   f"{len(gt)} twin objects for {len(SPEC['objects'])} spec objects")
        pts, labels, bad = [], [], []
        for o in gt.values():
            u, v = vision.world_to_pixel([o["xy"][0], o["xy"][1], o["top_z"]], sim.model, sim.data)
            if not (0 <= u < 640 and 0 <= v < 480 and o["top_z"] > scene.TABLE_Z):
                bad.append(o["name"])
            pts.append((u, v))
            labels.append(str(o["id"]))
        vision.draw_points(ov, pts, labels).save(OUT / "overhead_ids.png")
        ok &= check(not bad, f"every object on the table and in the overhead view{': missing ' + str(bad) if bad else ''}")
        return ok
    finally:
        sim.close()


def move_full_cup(handling):
    """Fresh twin, no slips: move the full glass to the tray -> (in_tray, spilled, total)."""
    sim = Sim.from_spec(SPEC, slip_prob=0.0, seed=0)
    try:
        o = next(o for o in sim.gt_objects() if o["name"] == FULL_CUP)
        sim.pick([o["xy"][0], o["xy"][1], o["top_z"]], handling)
        sim.place("tray", handling)
        spilled, total = sim.spilled_by_object()[FULL_CUP]
        return sim.gt_in_container(FULL_CUP, "tray"), spilled, total
    finally:
        sim.close()


def test_spill():
    careful = next(s["handling"] for s in SPEC["steps"] if s["pick"] == FULL_CUP)
    in_tray, spilled, total = move_full_cup(careful)
    ok = check(in_tray and spilled == 0, f"careful ({careful['approach']}, {careful['speed']}, upright): "
                                         f"in tray={in_tray}, spilled {spilled}/{total} balls")
    in_tray, spilled, total = move_full_cup(SPEC["handling_profiles"]["reckless"])
    print(f"[info] reckless (top, fast, not upright, 5 cm drop): in tray={in_tray}, spilled {spilled}/{total} balls")
    return ok


def test_episode():
    spec = copy.deepcopy(SPEC)
    spec["steps"] = [s for s in spec["steps"] if s["pick"] in EPISODE_STEPS]
    frames, events = [], []
    sim = Sim.from_spec(spec, slip_prob=0.2, seed=EPISODE_SEED, on_frame=frames.append,
                        live_size=(320, 240))
    try:
        report = run_episode(sim, MockBrain(sim, seed=0), spec, on_event=events.append)
        Image.fromarray(sim.render("overhead")).save(OUT / "episode_final_overhead.png")
        in_place = {s["pick"]: sim.gt_in_container(s["pick"], s["place"]) for s in spec["steps"]}
    finally:
        sim.close()
    n = save_gif(frames, OUT / "episode.gif")
    (OUT / "episode_report.json").write_text(json.dumps(report, indent=2) + "\n")
    statuses = [(e["order"], e["status"]) for e in events if e["type"] == "step"]
    print(f"[info] events: {statuses}")
    ok = check(events and events[-1]["type"] == "done" and events[-1]["report"] is report, "ends with the done event")
    ok &= check(report["retries"] >= 1 and any(st == "retry" for _, st in statuses),
                f"{report['retries']} retries (slip_prob=0.2, seed {EPISODE_SEED})")
    not_failed = [s["pick"] for s in report["steps"] if s["status"] != "failed"]
    ok &= check(not_failed and all(in_place[p] for p in not_failed),
                f"non-failed steps in their containers: {in_place}")
    ok &= check(n > 10 and (OUT / "episode.gif").stat().st_size > 0, f"GIF saved with {n} frames")
    print(f"[info] report: moved {report['moved']}, failed {report['failed']}, spilled {report['spilled_balls']}/"
          f"{report['total_balls']}, broken {report['broken']}, brain calls {report['brain_calls']}, "
          f"{report['wall_time_s']} s")
    return ok


# The human's voice task. On the full 18-object fixture twin every free spot is >= 10 cm from the Fritos bag (the
# 1.5 x 0.8 m desk is squeezed 3.75x along x onto WORKSPACE), so that case is printed, not asserted; this desk keeps
# the photo's chip bags, phones, and laptop.
PLACE_DESK = ("blue Doritos bag", "yellow Fritos bag", "black phone", "black phone 2", "phone in clear case",
              "white chip bag", "orange Ruffles bag", "silver laptop")
def test_table_placement():
    """"move the Ruffles bag next to the Fritos bag": MockBrain, no slips -> beside the Fritos bag, not on it, not
    overlapping anything, not near an edge."""
    from tidybot.placement import check_geometry

    from tidybot import placement

    full = copy.deepcopy(SPEC)
    full["steps"] = [{"order": 1, "object_id": 14, "body_name": "obj_14", "pick": "orange Ruffles bag",
                      "place": "table"}]
    lay = scene.plan_layout(full)
    objs = [{"id": p["id"], "name": p["name"], "xy": p["xy"], "yaw": p["yaw"], "half": list(scene.footprint_half(p))}
            for p in lay["objects"]]
    me = next(o for o in objs if o["name"] == "orange Ruffles bag")
    fr = next(o for o in objs if o["name"] == "yellow Fritos bag")
    r = placement.resolve({"relation": "next_to", "ref_id": fr["id"], "ref_name": fr["name"]}, objs, me)
    mh = placement._aabb_half(placement._rect(me))
    gap = placement._separation((r["xy"][0], r["xy"][1], 0.0, *mh), placement._rect(fr))
    print(f"[info] full 18-object twin (scale {lay['scale']}): nearest free spot {r['xy']} is {gap * 100:.0f} cm from "
          f"the Fritos bag ({r['note']}): not 'next to', a known gap")
    spec = copy.deepcopy(SPEC)
    spec["objects"] = [o for o in spec["objects"] if o["name"] in PLACE_DESK]
    by = {o["name"]: o for o in spec["objects"]}
    ruffles, fritos = by["orange Ruffles bag"], by["yellow Fritos bag"]
    step = {"order": 1, "object_id": ruffles["id"], "body_name": ruffles["body_name"], "pick": ruffles["name"],
            "place": "table", "allow_stack": False, "handling": dict(scene.HANDLING_NORMAL),
            "target": {"relation": "next_to", "ref_id": fritos["id"], "ref_name": fritos["name"], "region": None,
                       "xy_hint": None}}
    spec["steps"] = [step]
    sim = Sim.from_spec(spec, slip_prob=0.0, seed=0)
    try:
        Image.fromarray(sim.render("overhead")).save(OUT / "place_before.png")
        report = run_episode(sim, MockBrain(sim, seed=0), spec)
        Image.fromarray(sim.render("overhead")).save(OUT / "place_after.png")
        objs = sim.gt_objects()
        geo_ok, why = check_geometry(step["target"], objs, ruffles["id"])
        gt = {o["name"]: o for o in objs}
    finally:
        sim.close()
    att = report["steps"][0]["attempts"][-1]
    r, f = gt[ruffles["name"]], gt[fritos["name"]]
    print(f"[info] target {att.get('target_xy')} ({att.get('target_note')}), Ruffles at {r['xy']}, Fritos at {f['xy']}, "
          f"{att['t']} s per attempt")
    ok = check(report["moved"] == [ruffles["name"]], f"run_episode: {report['steps'][0]['status']} ({att['reason']})")
    ok &= check(geo_ok, f"geometry: {why}")
    ok &= check(r["bottom_z"] < scene.TABLE_Z + 0.012, f"not stacked (bottom {r['bottom_z']:.3f} m)")
    tx, ty = scene.TABLE["half"]
    ok &= check(abs(r["xy"][0]) < tx - scene.EDGE_MARGIN_M and abs(r["xy"][1]) < ty - scene.EDGE_MARGIN_M,
                "keeps the edge margin")
    return ok


def main():
    t = time.monotonic()
    ok = True
    for test in (test_render, test_table_placement, test_spill, test_episode):
        t1 = time.monotonic()
        ok &= test()
        print(f"       ({test.__name__}: {time.monotonic() - t1:.0f} s)")
    print("PASS" if ok else "FAIL", f"- {time.monotonic() - t:.0f} s, images in", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    sys.exit(main())
