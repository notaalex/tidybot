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


def main():
    t = time.monotonic()
    ok = True
    for test in (test_render, test_spill, test_episode):
        t1 = time.monotonic()
        ok &= test()
        print(f"       ({test.__name__}: {time.monotonic() - t1:.0f} s)")
    print("PASS" if ok else "FAIL", f"- {time.monotonic() - t:.0f} s, images in", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    sys.exit(main())
