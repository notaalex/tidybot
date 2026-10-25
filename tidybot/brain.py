"""The robot's "brain": every decision Gemma makes goes through this interface.

GemmaBrain calls Gemma 4 via the Gemini API (google-genai SDK).
MockBrain answers from simulator ground truth so the pipeline runs with no API key.
All prompts live in this file.
"""
import json
import os
import re

COORD_FORMATS = ("xy_pixels", "yx_pixels", "xy_1000", "yx_1000")
COORD_FORMAT = os.environ.get("COORD_FORMAT", "xy_pixels")


def normalize_point(p, W=640, H=480, fmt=None):
    """Convert a model-returned point to pixel (x, y), origin top-left.

    Google models sometimes return [y, x] and/or values normalized to 0-1000 instead of pixel [x, y].
    Run scripts/gemma_hello.py to detect which one Gemma 4 uses, then set COORD_FORMAT in .env.
    """
    if p is None:
        return None
    fmt = fmt or COORD_FORMAT
    a, b = float(p[0]), float(p[1])
    if fmt == "xy_pixels":
        return (a, b)
    if fmt == "yx_pixels":
        return (b, a)
    if fmt == "xy_1000":
        return (a / 1000 * W, b / 1000 * H)
    if fmt == "yx_1000":
        return (b / 1000 * W, a / 1000 * H)
    raise ValueError(f"unknown COORD_FORMAT {fmt}")


def parse_json(text):
    """Parse JSON from a model reply, tolerating ```json fences and surrounding text."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
        if m:
            return json.loads(m.group(1))
        raise


class Brain:
    def perceive_photo(self, photo) -> dict:
        """Real photo -> {"objects": [{name, category, shape, color_hex, point, endpoints?}], "cup": ..., "bin": ...}"""
        raise NotImplementedError

    def perceive(self, image, instruction) -> list:
        """Sim render -> [{name, category, point:[x,y], reason}]"""
        raise NotImplementedError

    def plan(self, objects, instruction) -> list:
        """-> [{"pick": name, "place": "cup" | "bin"}]"""
        raise NotImplementedError

    def locate(self, image, name):
        """-> [x, y] pixel of the named object, or None if not visible"""
        raise NotImplementedError

    def check(self, before, after, step) -> dict:
        """-> {"success": bool, "reason": str}"""
        raise NotImplementedError


# ---------------------------------------------------------------- prompts (M5)
PERCEIVE_PROMPT = """You see an overhead image of a desk (640x480 pixels, origin top-left).
Instruction: "{instruction}"
Return JSON: a list of objects on the desk (not the cup or bin), each with
  "name" (short, include color), "category" ("pen" | "trash" | "keep"),
  "point": [x, y] pixel at the object's center, "reason": short."""

PLAN_PROMPT = """TODO (M5): objects + instruction -> ordered JSON steps [{{"pick": name, "place": "cup"|"bin"}}].
Objects: {objects}
Instruction: "{instruction}" """

LOCATE_PROMPT = """TODO (M5): return JSON {{"point": [x, y]}} for "{name}" in this 640x480 overhead image, or {{"point": null}}."""

CHECK_PROMPT = """TODO (M5): first image = before, second = after. Step: pick "{pick}", place in {place}.
Is "{pick}" now inside the {place}? Return JSON {{"success": true|false, "reason": short}}."""

PERCEIVE_PHOTO_PROMPT = """TODO (M7): real top-down desk photo -> JSON with objects (name, category, shape,
color_hex, point [x, y] in this image's pixels, endpoints for pens) plus cup and bin if present."""


class GemmaBrain(Brain):
    def __init__(self, model=None):
        from google import genai  # imported here so MockBrain works without the SDK configured

        self.model = model or os.environ["GEMMA_MODEL"]
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    json_mode = True  # flips to False if the API rejects response_mime_type for this model

    def _call_json(self, prompt, images=()):
        """Send prompt + PIL images, return parsed JSON. Retries once on invalid JSON."""
        from google.genai import types

        contents = [*images, prompt]
        last_err = None
        for _ in range(2):
            cfg = types.GenerateContentConfig(response_mime_type="application/json") if self.json_mode else None
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=cfg)
            except Exception as e:  # JSON mode unsupported -> fall back to prompt-only JSON + parse_json
                if self.json_mode and "mime" in str(e).lower():
                    self.json_mode = False
                    continue
                raise
            try:
                return parse_json(resp.text)
            except (json.JSONDecodeError, TypeError) as e:
                last_err = e
        raise ValueError(f"Gemma returned invalid JSON twice: {last_err}")

    def perceive(self, image, instruction):
        objs = self._call_json(PERCEIVE_PROMPT.format(instruction=instruction), [image])
        for o in objs:
            o["point"] = normalize_point(o.get("point"))
        return objs

    # TODO (M5): plan, locate, check.  TODO (M7): perceive_photo.


class MockBrain(Brain):
    """Answers from simulator ground truth (M4). Lets the whole pipeline run without an API key."""

    def __init__(self, sim, noise_px=3.0, seed=0):
        self.sim = sim
        self.noise_px = noise_px
        self.seed = seed

    # TODO (M4): perceive/locate = sim.gt_objects() projected with vision.world_to_pixel + noise;
    #            plan = pens -> cup, trash -> bin, keep -> skip; check = sim.gt_in_container(...)
