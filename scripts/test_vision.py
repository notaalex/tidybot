"""Checkpoint for the static scene + camera math (run before M1 work starts).

1. Renders overhead and front views of the empty desk -> outputs/
2. Places colored markers at known world positions and checks that
   world_to_pixel lands on them in the rendered image (catches flips/sign errors).
3. Round trip: world -> pixel -> depth -> world error on the table surface.

Usage:  python scripts/test_vision.py
(Headless Linux: MUJOCO_GL=osmesa python scripts/test_vision.py)
"""
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tidybot.vision import pixel_to_world, world_to_pixel, draw_points  # noqa: E402

W, H = 640, 480
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Known marker positions on the table (top surface z = 0.40)
MARKERS = {
    "red": ((0.40, 0.25), (1, 0, 0)),
    "green": ((-0.45, -0.30), (0, 1, 0)),
    "blue": ((0.0, 0.0), (0, 0, 1)),
}


def load_with_markers():
    xml = (ROOT / "assets" / "desk.xml").read_text()
    markers = "".join(
        f'<geom type="cylinder" pos="{x} {y} 0.401" size="0.02 0.001" '
        f'rgba="{r} {g} {b} 1" contype="0" conaffinity="0"/>'
        for (x, y), (r, g, b) in MARKERS.values()
    )
    xml = xml.replace("</worldbody>", markers + "</worldbody>")
    # desk.xml has no external file references, so loading from a string is fine
    return mujoco.MjModel.from_xml_string(xml)


def main():
    model = load_with_markers()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, H, W)

    # 1. Renders
    for cam in ("overhead", "front"):
        renderer.update_scene(data, camera=cam)
        Image.fromarray(renderer.render()).save(OUT / f"empty_{cam}.png")
    renderer.update_scene(data, camera="overhead")
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    depth = renderer.render()
    renderer.disable_depth_rendering()

    # 2. Marker check: projected pixel vs. centroid of that color in the image
    ok = True
    pts, labels = [], []
    for name, ((x, y), col) in MARKERS.items():
        u, v = world_to_pixel([x, y, 0.40], model, data)
        chan = int(np.argmax(col))
        mask = (rgb[..., chan] > 180) & (rgb.sum(axis=2) - rgb[..., chan] < 120)
        vs, us = np.nonzero(mask)
        if len(us) == 0:
            print(f"[FAIL] {name} marker not visible in overhead image")
            ok = False
            continue
        err_px = np.hypot(us.mean() - u, vs.mean() - v)
        print(f"{name:6s} projected=({u:6.1f},{v:6.1f})  seen=({us.mean():6.1f},{vs.mean():6.1f})  err={err_px:4.1f}px")
        ok &= err_px < 4
        pts.append((u, v))
        labels.append(name)
    draw_points(rgb, pts, labels).save(OUT / "marker_check.png")

    # 3. Round trip on the table surface
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(200):
        p = np.array([rng.uniform(-0.55, 0.55), rng.uniform(-0.35, 0.35), 0.40])
        u, v = world_to_pixel(p, model, data)
        q = pixel_to_world(u, v, depth, model, data)
        errs.append(np.linalg.norm(q - p))
    errs = np.array(errs) * 100
    print(f"round trip error: mean {errs.mean():.2f} cm, max {errs.max():.2f} cm")
    ok &= errs.max() < 1.5

    print("PASS" if ok else "FAIL", "- images in", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
