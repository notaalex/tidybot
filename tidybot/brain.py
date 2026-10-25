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

    def analyze_scene(self, image, instruction) -> dict:
        """Real desk photo + instruction -> {"raw": parsed ANALYZE_PROMPT JSON, "raw_text": str,
        "model": model actually used, "warnings": [str]}. Risk levels come from tidybot.risk, never from here."""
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

# Robot loop (tidybot/agent.py). Literal JSON braces, so fill the {placeholders} with .replace().
# The sim twin draws objects as flat boxes with the object's photo on top (or plain colored shapes when the twin has
# no photo), so the prompts say how names map to what the render shows.
SIM_LOOK = """The image is a straight-down view of a robot's wooden table in a simulator. The light rectangle in the
middle is a photo of the user's desk, and the objects on it are flat boxes whose tops show a photo of the real object
(chip bags with their brand printing, wrappers, phones, stickers, a laptop), or plain colored rectangles when there is
no photo. Bottles and glasses are round cups seen from above (blue dots inside are the water); eyeglasses are two thin
rings joined by a bridge. The robot arm (white) sits on the left. Containers: the cup is a dark gray square box, the
bin is a green box, the tray is a flat white tray."""

# Asked for [x, y], Gemma 4 answered [y, x] for 3 of 5 objects on the twin's overhead crop (2026-10-25); asked for its
# native [y, x] it is consistent. Only the loop's locate uses this; ANALYZE_PROMPT keeps COORD_FORMAT.
LOCATE_FORMAT = os.environ.get("LOCATE_COORD_FORMAT", "yx_1000")

LOCATE_PROMPT = """{look}
The image is {width}x{height} pixels. {coords}
Find the object named "{name}" (match its color and shape). If it is not on the table outside the containers, look
inside the containers too.
Return JSON {"point": [y, x]} with the center of the object's visible top surface (y first), or {"point": null} if
you cannot see it."""

# Set-of-marks locate: tidybot.agent draws a numbered mark on every object it can segment and Gemma only picks a number
# (pointing with raw coordinates landed on the right object for 3 of 5 test objects on the twin).
LOCATE_MARKS_PROMPT = """{look}
Each object on the table has a numbered mark (a yellow disc with a black number) drawn on top of it.
Which numbered mark is on the "{name}"? Look at the object under each mark (its color, shape, and size), not at the
number. The marks are numbered by position, the numbers mean nothing else.{retry}
Return JSON {"mark": n, "reason": "at most 12 words"} or {"mark": null, "reason": "..."} if no mark is on it."""

LOCATE_RETRY_NOTE = """
Last attempt you chose mark {mark}, and the check after the move said it failed: "{reason}". If the object under mark
{mark} is not the "{name}", choose a different mark; choose it again only if you are sure it is the "{name}"."""

CHECK_PROMPT = """{look}
The first image was taken before the robot's move, the second one after it.
The robot tried to pick up "{pick}" and put it in the {place}.
Compare the two images. Success means "{pick}" is no longer at its old spot and now lies inside the {place}.
It fails if the object is still at its old spot, lies somewhere else on the table, or fell outside the {place}.
Return JSON {"success": true or false, "reason": "at most 15 words on what you see"}"""

# Table placements ("next to the Fritos bag", "to the back left corner of the desk").
CHECK_TABLE_PROMPT = """{look}
The first image was taken before the robot's move, the second one after it.
The robot tried to pick up "{pick}" and set it down on the table {where}.
Compare the two images. Is "{pick}" now {where}{stack_rule}? Success means it is no longer at its old spot, lies flat on
the desk {where}, close to it, {stack_text}
It fails if the object is still at its old spot, lies far from where it should be, sits on top of another object when
it should not, or fell off the desk.
Return JSON {"success": true or false, "reason": "at most 15 words on what you see"}"""

PERCEIVE_PHOTO_PROMPT = """TODO (M7): real top-down desk photo -> JSON with objects (name, category, shape,
color_hex, point [x, y] in this image's pixels, endpoints for pens) plus cup and bin if present."""

# Web demo risk review. Literal JSON braces, so fill {width} {height} {instruction} {coords} {box} with .replace().
# The reply is minified with true-only "flags" to keep it short: Gemma 4 writes about 45 tokens/s on the API.
ANALYZE_PROMPT = """You are the perception and safety module of a desk-tidying robot.
You see a photo of a desk, {width}x{height} pixels. It may be taken at an angle instead of from straight above,
and the desk may continue past the edges of the photo.
{coords}
The user's instruction: "{instruction}"

List every distinct object lying on the desk surface, including objects the instruction does not mention.
Ignore everything that is not on the desk surface: the floor, chairs, people, bags on the floor.
Return minified JSON only (no indentation, no line breaks), with exactly this shape:
{"desk_corners":[[x,y],[x,y],[x,y],[x,y]],"desk_size_m":[width,depth],"objects":[{"id":1,"name":"blue pen",\
"category":"pen","shape":"pen","size_class":"small","color_hex":"#1f4fd1","point":[x,y],"box":{box},\
"endpoints":[[x,y],[x,y]],"size_cm":[14,1,1],"target":true,"destination":"cup","liquid":"none","open":false,"flags":["near_edge"],\
"orientation":"lying flat, tip pointing left","handling":{"approach":"top","yaw_deg":0,"speed":"normal",\
"keep_upright":false,"grip":"normal","release_height_cm":2,"place":"drop into the cup"},\
"reason":"Light and sturdy, safe to move."}]}

Rules:
- desk_corners: the four corners of the visible desk surface region, in the order top-left, top-right, bottom-right,
  bottom-left. The desk's far edge is often slanted in the photo: put top-left exactly where the far edge meets the
  desk's left edge or the photo's left border, and top-right where the far edge meets the desk's right edge or the
  photo's right border, so the floor, chairs, and people beyond the far edge stay outside the four corners. Where
  the desk continues past the bottom of the photo, use the photo's bottom corners. null only if no desk edge is
  visible at all.
- desk_size_m: your estimate of the real width and depth in meters of the desk surface inside desk_corners. Use
  objects of known size as a ruler: a phone is about 0.15 m long, a laptop about 0.31 m wide, a chip bag about
  0.25 m long. null if you are unsure.
- name: short, with color or brand, e.g. "blue pen", "Doritos bag". Each name unique.
- color_hex: the object's main color.
- category: pen | trash | drink | glasses | electronic | container | other.
- container_type: add "container_type": "cup" | "bin" | "tray" only to objects of category container.
- point: the center of the object. box: its tight bounding box. Both must lie on the object itself.
- endpoints: only for elongated objects (a pen's tip and cap; eyeglasses from hinge to hinge across the front of the
  frame). Leave the key out for other objects.
- One entry per physical object, small ones included (foil scraps, caps, stickers): two phones are two objects,
  two stickers that touch are two objects, a bottle and its separate cap are two objects. A phone in a case is a
  phone.
- shape: pen | paper | can | phone | box | cup_liquid | glasses, the closest match. cup_liquid is any open cup,
  glass, mug, or open bottle (its cap is off) that holds a drink. phone for phones and tablets. paper for wrappers, foil, crumpled
  paper, and stickers. box when nothing else fits (chip bags, laptops, books).
- size_class: small | medium | large.
- A pen cup, bin, or tray on the desk is category container. A mug, glass, or bottle holding a drink is category
  drink, not a container.
- target: true only if the instruction asks to move this object or a group it belongs to ("trash" covers wrappers,
  empty bags, foil, and bottle caps; "my phones" covers every phone, in a case or not). Containers are never targets. Objects the instruction says to leave are not
  targets. An object named only as a place ("next to the Fritos") is not a target: it stays where it is.
- destination: for targets, where the instruction puts it: "cup" | "bin" | "tray", or a spot on the desk:
  {"relation":"next_to","ref":3} with relation next_to | left_of | right_of | in_front_of | behind | on_top_of and
  ref = the id of the object it goes beside (on_top_of only when the instruction explicitly asks to stack or put it
  on something; to stack several targets, keep one in place as the base with target false), or
  {"relation":"region","region":"left"} with region left | right | front | back | center | front_left |
  front_right | back_left | back_right (as seen in the photo, front = bottom). To group objects (by kind, or all
  in one area): the first object of each group gets the group's region, and every other member goes next_to an
  earlier member of the same group. If the instruction names no place, use cup for pens and writing tools, bin
  for trash, and tray for anything that should be set aside safely. null when target is false.
- size_cm: your estimate of the object's real [length, width, height] in centimeters.
- liquid: none | partial (some liquid, not full) | full.
- open: true when the object holds or can hold liquid and has no cap or lid on it, e.g. an uncapped bottle, a glass,
  a mug. A bottle whose cap lies separately on the desk is open. false otherwise (a capped bottle, a closed can,
  anything that cannot hold liquid).
- flags: only the attributes that are true, from: fragile, sharp, hot, electronic, near_edge, tipped, stacked,
  lenses_down, folded. [] when none is true. electronic: phones, laptops, tablets, chargers, headphones, anything with
  a battery or a screen. near_edge: within a few cm of the desk edge. tipped: lying on its side or upside down
  when it normally stands (an upright bottle seen at an angle is not tipped). stacked: on top of or under another object. lenses_down and folded: eyeglasses only.
  Describe only what you see.
- orientation: at most 6 words for people, e.g. "upright, near the laptop" or "unfolded, lenses down".
- Do not output any risk level or risk score.
- handling: only for objects with target true; leave the key out for every other object (the robot won't touch them).
  Every other key (liquid, open, flags, target, size_cm) is required on every object, targets or not.
  How a careful robot gripper should pick up and place this specific object. approach: top | side.
  yaw_deg: extra gripper rotation in degrees relative to the object's long axis, usually 0. speed: slow | normal |
  fast. keep_upright: true or false. grip: gentle | normal | firm. release_height_cm: 0 to 5. place: a few words.
  Open liquids: side approach, slow, keep upright. Eyeglasses: grasp at the bridge, yaw aligned with the frame, slow,
  place lenses up.
- reason: at most 12 words: what could go wrong when moving it, or why it is safe."""

# How ANALYZE_PROMPT asks for coordinates, per COORD_FORMAT, so the request always matches how replies are parsed.
ANALYZE_COORDS = {
    "xy_1000": ("All coordinates are [x, y] normalized to 0-1000: x is 0 at the left edge and 1000 at the right edge, "
                "y is 0 at the top edge and 1000 at the bottom edge.", "[x_min, y_min, x_max, y_max]"),
    "yx_1000": ("All coordinates are [y, x] normalized to 0-1000: y is 0 at the top edge and 1000 at the bottom edge, "
                "x is 0 at the left edge and 1000 at the right edge.", "[y_min, x_min, y_max, x_max]"),
    "xy_pixels": ("All coordinates are [x, y] in pixels, origin at the top-left.", "[x_min, y_min, x_max, y_max]"),
    "yx_pixels": ("All coordinates are [y, x] in pixels, origin at the top-left.", "[y_min, x_min, y_max, x_max]"),
}

# A short second call that runs in parallel with ANALYZE_PROMPT: inside the long object list (or next to desk_size_m),
# Gemma 4 tends to return a level far edge that includes the floor; asked only this, it follows a slanted far edge
# (fixtures/photos/desk_screenshot.png: left end at y = 105-114 of 1000 in 8 of 8 runs, instead of 88-92).
ANALYZE_DESK_PROMPT = """You see a photo of a desk, {width}x{height} pixels, possibly taken at an angle.
{coords}
Find the four corners of the visible desk surface: top-left, top-right, bottom-right, bottom-left.
The desk's far edge may be slanted in this photo. Put top-left exactly where the desk's far edge meets the desk's left
edge or the photo's left border, and top-right where the far edge meets the desk's right edge or the photo's right
border. Where the desk continues past the bottom of the photo, use the photo's bottom corners. Use null if no desk
edge is visible.
Return JSON {"desk_corners": [[x,y],[x,y],[x,y],[x,y]]}"""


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

    # Model-fallback helper. Under load, Gemma on the Gemini API answers 429 / 500 / 503, or queues the request for a
    # minute before the first token. Rule: retry the model once after a short backoff, then fall back to GEMMA_MODEL.
    # Replies are streamed, so a model that is answering gets the whole budget and a queued one is dropped early.
    RETRYABLE_CODES = (429, 500, 503)
    FALLBACK_BACKOFF_S = 2.0
    FIRST_CHUNK_S = 25.0   # no first token by then (with a fallback model available) -> treat as overloaded
    MIN_DEADLINE_S = 10.0  # the Gemini API rejects request deadlines under 10 s

    def _generate_with_fallback(self, contents, config=None, timeout_s=90.0, model=None):
        """generate_content (streamed) with the fallback rule -> (reply_text, model_used, warnings).

        timeout_s is the budget for the whole call. Raises TimeoutError when it runs out, and the last google.genai
        APIError for anything else (a rejected key fails at once, it is never retried).
        """
        import time

        import httpx
        from google.genai import errors, types

        deadline = time.monotonic() + timeout_s
        first = model or self.model
        fallback = os.environ.get("GEMMA_MODEL")
        models = [first] + ([fallback] if fallback and fallback != first else [])
        failures = []  # "model (why)", for the warning
        for i, name in enumerate(models):
            has_fallback = i < len(models) - 1
            for attempt in range(2):
                left = deadline - time.monotonic()
                if left < self.MIN_DEADLINE_S:
                    raise TimeoutError("Gemma ran out of time")
                cfg = config.model_copy() if config is not None else types.GenerateContentConfig()
                cfg.http_options = types.HttpOptions(timeout=int(left * 1000))
                try:
                    text = self._stream_text(name, contents, cfg, deadline,
                                             self.FIRST_CHUNK_S if has_fallback else None)
                except errors.APIError as e:
                    if (e.code in self.RETRYABLE_CODES and attempt == 0
                            and deadline - time.monotonic() > self.FALLBACK_BACKOFF_S + self.MIN_DEADLINE_S):
                        time.sleep(self.FALLBACK_BACKOFF_S)
                        continue
                    if has_fallback and e.code in (*self.RETRYABLE_CODES, 504):
                        failures.append(f"{name} (HTTP {e.code})")
                        break
                    if e.code == 504:
                        raise TimeoutError("Gemma ran out of time") from e
                    raise
                except (TimeoutError, httpx.TimeoutException) as e:
                    if has_fallback:
                        failures.append(f"{name} (no answer within {self.FIRST_CHUNK_S:.0f} s)")
                        break
                    raise TimeoutError("Gemma ran out of time") from e
                warnings = [f"{', '.join(failures)} did not answer, so {name} analyzed this photo."] if failures else []
                return text, name, warnings
        raise TimeoutError("Gemma ran out of time")  # not reached: the last model either returns or raises

    def _stream_text(self, model, contents, config, deadline, first_chunk_s=None):
        """Stream one reply in a worker thread -> full text. Raises TimeoutError when no chunk arrives within
        first_chunk_s, or the reply is not complete by `deadline` (time.monotonic()). An abandoned request ends
        on its own at the server deadline set in config."""
        import queue
        import threading
        import time

        q = queue.Queue()

        def run():
            try:
                for chunk in self.client.models.generate_content_stream(model=model, contents=contents, config=config):
                    q.put(("chunk", chunk.text or ""))
                q.put(("done", None))
            except Exception as e:  # handed to the caller's thread
                q.put(("error", e))

        threading.Thread(target=run, daemon=True, name=f"gemma-{model}").start()
        parts, wait = [], first_chunk_s
        while True:
            left = deadline - time.monotonic()
            try:
                kind, value = q.get(timeout=max(0.05, min(left, wait) if wait is not None else left))
            except queue.Empty:
                raise TimeoutError(f"{model} did not answer in time") from None
            if kind == "chunk":
                parts.append(value)
                wait = None
            elif kind == "done":
                return "".join(parts)
            else:
                raise value

    @staticmethod
    def _close_json(text):
        """Append the closing brackets a reply forgot (seen: a minified reply that lacks its final '}')."""
        text = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", text.strip())
        stack, in_str, esc = [], False, False
        for ch in text:
            if in_str:
                esc, in_str = (False, True) if esc else (ch == "\\", ch != '"')
            elif ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack:
                stack.pop()
        return text + ('"' if in_str else "") + "".join(reversed(stack))

    def analyze_scene(self, image, instruction, timeout_s=90.0, fmt=None):
        """PIL photo + instruction -> {"raw", "raw_text", "model", "coord_format", "warnings"} (see Brain).

        The prompt asks for coordinates in `fmt` (default COORD_FORMAT), and the reply is returned unnormalized:
        tidybot.review normalizes it with the stored photo's real size. Retries once on invalid JSON.
        """
        import time

        from google.genai import types

        fmt = fmt or COORD_FORMAT
        coords, box = ANALYZE_COORDS[fmt]
        W, H = image.size
        prompt = (ANALYZE_PROMPT.replace("{width}", str(W)).replace("{height}", str(H))
                  .replace("{coords}", coords).replace("{box}", box)
                  .replace("{instruction}", " ".join(instruction.split()).replace('"', "'")))
        deadline = time.monotonic() + timeout_s
        desk = self._start_desk_call(image, fmt, timeout_s)
        model, warnings, last_err, tries = None, [], None, 0
        while tries < 2:
            cfg = types.GenerateContentConfig(response_mime_type="application/json") if self.json_mode else None
            try:
                text, model, w = self._generate_with_fallback(
                    [image, prompt], cfg, deadline - time.monotonic(), model=model)
            except TimeoutError as e:
                raise TimeoutError(f"Gemma took longer than {timeout_s:.0f} s") from e
            except Exception as e:  # JSON mode unsupported -> prompt-only JSON + parse_json
                if self.json_mode and "mime" in str(e).lower():
                    self.json_mode = False
                    continue
                raise
            warnings += w
            tries += 1
            try:
                raw = parse_json(text)
            except (json.JSONDecodeError, TypeError):
                try:
                    raw = json.loads(self._close_json(text))
                except (json.JSONDecodeError, TypeError) as e:
                    last_err = e
                    continue
            if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict) and "objects" in raw[0]:
                raw = raw[0]  # the whole answer wrapped in a list (seen with gemma-4-26b-a4b-it)
            elif isinstance(raw, list):  # a bare object list
                raw = {"desk_corners": None, "objects": raw}
            if isinstance(raw, dict) and isinstance(raw.get("objects"), list):
                desk["thread"].join(timeout=max(0.0, deadline - time.monotonic()))
                d = desk.get("reply")
                if isinstance(d, dict) and isinstance(d.get("desk_corners"), list) and len(d["desk_corners"]) == 4:
                    raw = {**raw, "desk_corners": d["desk_corners"], "desk_corners_source": "desk call",
                           "objects_reply_desk_corners": raw.get("desk_corners")}
                    text = f"{text}\n{desk['text']}"
                return {"raw": raw, "raw_text": text, "model": model, "coord_format": fmt, "warnings": warnings}
            last_err = TypeError("the reply has no 'objects' list")
        raise ValueError(f"Gemma returned invalid JSON twice: {last_err}")

    def _start_desk_call(self, image, fmt, timeout_s):
        """Start ANALYZE_DESK_PROMPT in a thread -> dict that gets "reply" (parsed JSON) and "text" on success.
        Best effort: any failure leaves the desk_corners from the objects reply in place."""
        import threading

        from google.genai import types

        coords = ANALYZE_COORDS[fmt][0]
        W, H = image.size
        prompt = (ANALYZE_DESK_PROMPT.replace("{width}", str(W)).replace("{height}", str(H))
                  .replace("{coords}", coords))
        out = {}

        def run():
            try:
                cfg = types.GenerateContentConfig(response_mime_type="application/json") if self.json_mode else None
                text, _, _ = self._generate_with_fallback([image, prompt], cfg, min(timeout_s, 30.0))
                out["reply"], out["text"] = parse_json(text), text
            except Exception:  # noqa: BLE001 - best effort, see docstring
                pass

        out["thread"] = threading.Thread(target=run, daemon=True, name="gemma-desk")
        out["thread"].start()
        return out

    # ------------------------------------------------------------ robot loop: locate + check (tidybot/agent.py)
    calls = 0              # Gemma requests made by locate / check (an instance attribute after the first call)
    crop_input = True      # tidybot.agent sends locate the upscaled table crop of the render, not the whole frame
    loop_model = None      # model that answered the last locate / check (after any fallback)
    loop_warnings = ()     # fallback warnings from locate / check, oldest first
    LOOP_TIMEOUT_S = 60.0

    def _loop_json(self, prompt, images):
        """One locate / check request with the fallback rule -> parsed JSON (one retry on invalid JSON)."""
        from google.genai import types

        images = [_as_pil(im) for im in images]
        last_err = None
        for _ in range(2):
            self.calls = self.calls + 1
            cfg = types.GenerateContentConfig(response_mime_type="application/json") if self.json_mode else None
            text, model, warnings = self._generate_with_fallback([*images, prompt], cfg, self.LOOP_TIMEOUT_S)
            self.loop_model = model
            if warnings:
                self.loop_warnings = (*self.loop_warnings, *warnings)
            try:
                return parse_json(text)
            except (json.JSONDecodeError, TypeError) as e:
                last_err = e
        raise ValueError(f"Gemma returned invalid JSON twice: {last_err}")

    uses_marks = True      # tidybot.agent passes numbered marks (set-of-marks) to locate
    last_locate = None     # {"method": "marks" | "point", "mark", "candidates", "reason"} of the last locate call

    def locate(self, image, name, marks=None, marked_image=None, retry=None):
        """Overhead render (or table crop) + object name -> (x, y) in this image's pixels, or None if Gemma cannot see it.

        marks: [{"n", "xy"}] in this image's pixels, drawn on marked_image. Gemma then picks a mark number and locate
        returns that mark's xy; raw pointing on `image` is the fallback when there are no marks or no valid answer.
        retry: {"mark", "reason"} from the failed previous attempt (the mark as numbered in this image)."""
        if marks and marked_image is not None:
            note = ""
            if retry and retry.get("mark") is not None:
                note = (LOCATE_RETRY_NOTE.replace("{mark}", str(retry["mark"])).replace("{name}", str(name))
                        .replace("{reason}", str(retry.get("reason") or "not placed").replace('"', "'")))
            prompt = (LOCATE_MARKS_PROMPT.replace("{look}", SIM_LOOK).replace("{retry}", note)
                      .replace("{name}", str(name).replace('"', "'")))
            raw = self._loop_json(prompt, [marked_image])
            if isinstance(raw, list) and raw and isinstance(raw[0], dict):
                raw = raw[0]
            n = raw.get("mark") if isinstance(raw, dict) else None
            try:
                n = int(n) if n is not None else None
            except (TypeError, ValueError):
                n = None
            hit = next((m for m in marks if m["n"] == n), None)
            if hit is not None:
                self.last_locate = {"method": "marks", "mark": n, "candidates": len(marks),
                                    "reason": str(raw.get("reason") or "")}
                return [float(hit["xy"][0]), float(hit["xy"][1])]
        self.last_locate = {"method": "point", "mark": None, "candidates": len(marks or []), "reason": ""}
        im = _as_pil(image)
        W, H = im.size
        prompt = (LOCATE_PROMPT.replace("{look}", SIM_LOOK).replace("{width}", str(W)).replace("{height}", str(H))
                  .replace("{coords}", ANALYZE_COORDS[LOCATE_FORMAT][0]).replace("{name}", str(name).replace('"', "'")))
        raw = self._loop_json(prompt, [im])
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            raw = raw[0]
        p = raw.get("point") if isinstance(raw, dict) else raw
        if isinstance(p, dict):  # {"x": .., "y": ..}
            p = [p.get("x"), p.get("y")]
        if not (isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p)):
            return None
        x, y = normalize_point(p, W, H, LOCATE_FORMAT)
        return [float(min(max(x, 0), W - 1)), float(min(max(y, 0), H - 1))]

    def check(self, before, after, step):
        """Before / after renders + the step -> {"success": bool, "reason": str}, judged by Gemma."""
        pick = str(step.get("pick") or step.get("name") or "the object").replace('"', "'")
        place = str(step.get("place") or "container")
        if place == "table":
            from .placement import describe

            where = str(step.get("destination_text") or describe(step.get("target"), step.get("allow_stack")))
            stack = bool(step.get("allow_stack")) and (step.get("target") or {}).get("relation") == "on_top_of"
            prompt = (CHECK_TABLE_PROMPT.replace("{look}", SIM_LOOK).replace("{pick}", pick).replace("{where}", where)
                      .replace("{stack_rule}", "" if stack else ", not on top of anything")
                      .replace("{stack_text}", "resting on top of it as asked." if stack
                               else "and not on top of any other object."))
        else:
            prompt = CHECK_PROMPT.replace("{look}", SIM_LOOK).replace("{pick}", pick).replace("{place}", place)
        raw = self._loop_json(prompt, [before, after])
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            raw = raw[0]
        if not isinstance(raw, dict) or "success" not in raw:
            raise ValueError("Gemma's check reply has no 'success' field")
        ok = raw["success"]
        if isinstance(ok, str):
            ok = ok.strip().lower() in ("true", "yes", "1")
        return {"success": bool(ok), "reason": str(raw.get("reason") or "").strip() or ("done" if ok else "not placed")}


def _as_pil(image):
    """np.ndarray (HxWx3 uint8) or PIL image -> PIL image."""
    if hasattr(image, "size") and hasattr(image, "convert"):
        return image
    from PIL import Image

    return Image.fromarray(image)


class MockBrain(Brain):
    """Answers from simulator ground truth (M4). Lets the whole pipeline run without an API key."""

    model = "mock"

    def __init__(self, sim, noise_px=3.0, seed=0, camera="overhead"):
        import numpy as np

        self.sim = sim
        self.noise_px = float(noise_px)
        self.seed = seed
        self.camera = camera
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def locate(self, image, name):
        """The named object's ground-truth top center projected onto the camera image, plus Gaussian pixel noise.
        None when the object is unknown, fell off the table, or is outside the image."""
        from . import scene, vision

        self.calls += 1
        H, W = image.shape[:2] if hasattr(image, "shape") else image.size[::-1]
        b = self.sim.resolve(name)
        if b is None:
            return None
        o = next((g for g in self.sim.gt_objects() if g["body_name"] == b), None)
        if o is None or o["z"] < scene.TABLE_Z - 0.05:
            return None
        u, v = vision.world_to_pixel([o["xy"][0], o["xy"][1], o["top_z"]], self.sim.model, self.sim.data,
                                     self.camera, W, H)
        u, v = u + self.rng.normal(0, self.noise_px), v + self.rng.normal(0, self.noise_px)
        if not (0 <= u < W and 0 <= v < H):
            return None
        return [float(u), float(v)]

    def check(self, before, after, step):
        """Ground truth: is the step's object resting inside the step's container? For a table placement: is it
        where the target asked (gap below ~6 cm on the requested side, no overlap, not stacked unless allowed)?"""
        self.calls += 1
        name = step.get("body_name") or step.get("pick")
        place = step.get("place")
        if place == "table":
            from .placement import check_geometry

            b = self.sim.resolve(name)
            objs = self.sim.gt_objects()
            me = next((g for g in objs if g["body_name"] == b), None)
            if me is None:
                return {"success": False, "reason": f"{step.get('pick', name)} is missing"}
            ok, why = check_geometry(step.get("target"), objs, me["id"], allow_stack=bool(step.get("allow_stack")))
            return {"success": ok, "reason": f"{step.get('pick', name)}: {why}"}
        if self.sim.gt_in_container(name, place):
            return {"success": True, "reason": f"{step.get('pick', name)} is in the {place}"}
        b = self.sim.resolve(name)
        o = next((g for g in self.sim.gt_objects() if g["body_name"] == b), None) if b else None
        where = "missing"
        if o is not None:
            where = f"in the {o['container']}" if o["container"] else f"on the table at ({o['xy'][0]:.2f}, {o['xy'][1]:.2f})"
        return {"success": False, "reason": f"{step.get('pick', name)} is not in the {place}: it is {where}"}
