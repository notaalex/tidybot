"""First contact with Gemma 4. Run this before anything else that calls Gemma.

Checks, in order:
  1. API key + model name work (plain text call)
  2. JSON mode (response_mime_type="application/json") works for this model
  3. Pointing: renders 3 colored discs at known positions, asks Gemma to point at them,
     and detects which coordinate format Gemma uses -> tells you what to put in COORD_FORMAT.
     Saves outputs/gemma_points.png with Gemma's points drawn.

Usage:
  cp .env.example .env   # fill in GEMINI_API_KEY and GEMMA_MODEL
  python scripts/gemma_hello.py
  python scripts/gemma_hello.py --image my_desk.jpg   # also try pointing on a real photo
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tidybot.brain import COORD_FORMATS, normalize_point, parse_json  # noqa: E402
from tidybot.vision import draw_points, world_to_pixel  # noqa: E402

W, H = 640, 480
OUT = ROOT / "outputs"

POINT_PROMPT = """This is an overhead image of a table, {w}x{h} pixels, origin at the top-left.
There are three small colored discs on it: red, green, and blue.
Return JSON: a list like [{{"color": "red", "point": [x, y]}}, ...] giving the pixel
coordinates of the center of each disc."""


def render_markers():
    """Render the desk with 3 discs; return (PIL image, {color: true (u, v)})."""
    import mujoco
    from test_vision import MARKERS, load_with_markers

    model = load_with_markers()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, H, W)
    r.update_scene(data, camera="overhead")
    img = Image.fromarray(r.render())
    truth = {c: world_to_pixel([x, y, 0.40], model, data) for c, ((x, y), _) in MARKERS.items()}
    return img, truth


def detect_format(answers, truth):
    """answers: [{"color", "point"}]. Returns (best_format, {format: mean pixel error})."""
    errs = {}
    for fmt in COORD_FORMATS:
        e = []
        for a in answers:
            if a.get("color") in truth and a.get("point"):
                x, y = normalize_point(a["point"], W, H, fmt=fmt)
                tu, tv = truth[a["color"]]
                e.append(np.hypot(x - tu, y - tv))
        errs[fmt] = float(np.mean(e)) if e else float("inf")
    return min(errs, key=errs.get), errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="optional real photo to test pointing on")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    model = os.environ.get("GEMMA_MODEL")
    key = os.environ.get("GEMINI_API_KEY")
    if not model or not key:
        sys.exit("Set GEMINI_API_KEY and GEMMA_MODEL in .env (e.g. GEMMA_MODEL=gemma-4-26b-a4b-it)")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    OUT.mkdir(exist_ok=True)

    # 1. Plain text
    t = time.time()
    resp = client.models.generate_content(model=model, contents="Reply with exactly: hello from gemma")
    print(f"[1] text: {resp.text.strip()!r}  ({time.time() - t:.1f}s)")

    # 2. JSON mode
    json_cfg = types.GenerateContentConfig(response_mime_type="application/json")
    try:
        resp = client.models.generate_content(
            model=model, contents='Return JSON {"ok": true}', config=json_cfg)
        print(f"[2] JSON mode works: {parse_json(resp.text)}")
    except Exception as e:
        json_cfg = None
        print(f"[2] JSON mode NOT supported ({str(e)[:120]}...). brain.py falls back to prompt-only JSON.")

    # 3. Pointing + coordinate format
    img, truth = render_markers()
    t = time.time()
    resp = client.models.generate_content(
        model=model, contents=[img, POINT_PROMPT.format(w=W, h=H)], config=json_cfg)
    answers = parse_json(resp.text)
    if isinstance(answers, dict):  # tolerate {"discs": [...]} style wrappers
        answers = next((v for v in answers.values() if isinstance(v, list)), [])
    print(f"[3] raw answer ({time.time() - t:.1f}s): {answers}")
    best, errs = detect_format(answers, truth)
    for fmt, e in sorted(errs.items(), key=lambda kv: kv[1]):
        print(f"      {fmt:10s} mean error {e:7.1f} px")
    verdict = "good" if errs[best] < 15 else "rough - check the image"
    print(f"    => set COORD_FORMAT={best} in .env ({verdict})")
    pts = [normalize_point(a["point"], W, H, fmt=best) for a in answers if a.get("point")]
    draw_points(img, pts, [a.get("color", "?") for a in answers if a.get("point")]).save(OUT / "gemma_points.png")
    print(f"    saved {OUT / 'gemma_points.png'}")

    # Optional: real photo
    if args.image:
        photo = Image.open(args.image).convert("RGB")
        pw, ph = photo.size
        prompt = (f"Top-down photo of a desk, {pw}x{ph} pixels, origin top-left. List every object on it. "
                  'Return JSON: [{"name": "...", "point": [x, y]}] with the pixel center of each object.')
        resp = client.models.generate_content(model=model, contents=[photo, prompt], config=json_cfg)
        objs = parse_json(resp.text)
        if isinstance(objs, dict):
            objs = next((v for v in objs.values() if isinstance(v, list)), [])
        pts = [normalize_point(o["point"], pw, ph, fmt=best) for o in objs if o.get("point")]
        draw_points(photo, pts, [o.get("name", "?") for o in objs if o.get("point")]).save(OUT / "gemma_photo_points.png")
        print(f"[4] {len(objs)} objects on your photo -> {OUT / 'gemma_photo_points.png'} (look at it!)")


if __name__ == "__main__":
    main()
