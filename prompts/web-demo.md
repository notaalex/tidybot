# Prompt: TidyBot-Gemma web demo (risk review + sim handoff, no robot yet)

> **For the human:** paste this whole file into a fresh Claude Code session at the repo root (or say "read prompts/web-demo.md and do it").
> You will be asked for two things along the way: a real top-down desk photo for the fixture, and a few minutes to try the page on your phone.

You are working in the `tidybot-gemma` repo as **Person C (web)**.
Read `STATUS.md` first and update it last, before you end the session.
This prompt is your full spec for this session.
For anything web-related it supersedes `PROJECT_BRIEF.md` and `app.py`: the brief on `main` still describes an older Gradio plan with corner clicking that the team has dropped.
Don't edit `PROJECT_BRIEF.md`; it is being rewritten separately.

---

## 1. Goal

Build a **local demo website** where a user:

1. takes or uploads a photo of a real desk and types or speaks an instruction ("Tidy my desk: pen in the cup, trash in the bin, drinks and glasses on the tray"),
2. gets a **risk report**: Gemma 4 identifies every object and its risk-relevant attributes, and a Python rubric (never Gemma) turns those into Low / Medium / High / Never,
3. reviews what the robot should move: High-risk items are **skipped by default** and the user is asked "Continue moving it?" (Skip / Move it carefully),
4. **confirms** a plain-language recap ("I will move these, in this order; I will not move these"),
5. gets the **output**: the final risk assessment, a simple visualization of the plan, and a **sim spec** (`sim_spec.json` + `sim_handoff.md`) that another agent will use to build the MuJoCo digital twin and run the robot.

```
photo (webcam, phone camera, or file) + instruction (typed or spoken)
  -> Gemma 4 via Gemini API: objects, boxes, attributes, handling, desk corners (JSON)
  -> Python: validate, normalize points, map to table coordinates, risk rubric, defaults
  -> Step 2 risk review: per-object choices (High = Skip by default)
  -> Step 3 confirm: "I will move ... / I will not move ..." (server-computed plan)
  -> Step 4 output: risk recap + plan visualization + sim_spec.json + sim_handoff.md in outputs/<session_id>/
```

### Out of scope (do not build)

- No MuJoCo, no robot loop, no live video, no MJPEG/SSE, no run report, no eval.
  Those come later as `/api/run`, `/api/events/{id}`, `/stream/{id}`, `/api/report/{id}`; Step 4 will later gain a "Run in sim" button, so leave room for it, but don't stub it.
- **No corner tapping.** The user never taps the photo. Gemma estimates the desk corners; Python falls back to the image frame when it can't.
- No server-side transcription (faster-whisper). Voice is browser-only.
- Don't modify `tidybot/sim.py`, `tidybot/scene.py`, `tidybot/vision.py`, `tidybot/real2sim.py`, `tidybot/agent.py`, anything in `assets/`, `scripts/test_sim.py`, `scripts/run_agent.py`, `scripts/eval.py`.
  You may **import** from `scene.py` and `real2sim.py` (see section 2).

---

## 2. Context you need

- **Team roles:** A = sim (`scene.py`, `sim.py`, `vision.py`, `real2sim.py`). B = Gemma prompts + risk (`brain.py` prompts, `risk.py`). C = web (you: `server/`, `web/`).
  This session also writes `brain.analyze_scene` + `ANALYZE_PROMPT` and `tidybot/risk.py` because the page needs them working; when you finish, tell B so they can take over the prompt and rubric.
- **Hackathon tracks:** "Best Use of Gemma 4" and "Best Open-Source AI Project". Gemma 4 must stay the core AI, and the repo stays Apache-2.0.
- **Setup:** conda env `tidybot` from `environment.yml` (see README): `conda env create -f environment.yml && conda activate tidybot`, then `cp .env.example .env` and fill in the key.
  After you edit `requirements.txt`, run `conda env update -f environment.yml`. Gradio stays installed until the env is recreated; that's harmless.
- **Existing code to reuse (don't reimplement):**
  - `tidybot/brain.py`: `parse_json(text)`, `normalize_point(p, W, H, fmt=None)`, and `GemmaBrain._call_json(prompt, images)` (JSON mode with automatic fallback, one retry on invalid JSON).
    `COORD_FORMAT` is read from the environment **at import time**, so call `load_dotenv()` before importing `tidybot.brain`.
  - `tidybot/real2sim.py`: `table_homography(corners_px)` and `map_points(H, points_px)`.
    Corner order is top-left, top-right, bottom-right, bottom-left as seen in the photo; the output is table `(x, y)` in meters as **numpy float32**, so convert with `round(float(v), 3)` before JSON.
  - `tidybot/scene.py`: `SHAPES` (shape table), `CUP`, `BIN` (default container `xy`, `inner_half`, `wall_h`), `TABLE_Z`.
    It imports nothing heavy, so it's safe to import from the server.
    `SHAPES` has no `cup_liquid` or `glasses` yet (A adds them); validate shapes against `KNOWN_SHAPES = set(SHAPES) | {"cup_liquid", "glasses"}`.
  - `scripts/gemma_hello.py --image <photo>`: checks the key, JSON mode, and Gemma's coordinate format, and draws Gemma's points on your photo.
    It tests the model in `GEMMA_MODEL`, so run it as `GEMMA_MODEL=gemma-4-31b-it python scripts/gemma_hello.py --image <photo>` to check the analysis model.
- **Sim conventions the spec must use:** meters; table 1.2 x 0.8 m centered at the origin (x in [-0.6, 0.6], y in [-0.4, 0.4]); table top at z = 0.40; as seen from the overhead camera, image right = +x and image up = +y.
  The existing scene-builder object format is `{"name", "category", "shape", "rgba": [r, g, b, 1], "xy": [x, y], "yaw": radians}`; the spec extends it.

---

## 3. Tech stack (decided, don't change)

- **Backend:** FastAPI + Uvicorn. Run `uvicorn server.main:app --reload`, open http://localhost:8000.
  Keep `server/main.py` thin; put logic in `tidybot/` so it's testable without HTTP.
- **Frontend:** `web/index.html` + `web/app.js`, vanilla JS (ES modules are fine), Tailwind via CDN, no build step, no framework.
  A small `web/style.css` is fine for things Tailwind can't do.
- **AI:** Gemma 4 through the Gemini API with the `google-genai` SDK.
  Model from `GEMMA_RISK_MODEL` (default `gemma-4-31b-it`), falling back to `GEMMA_MODEL`; never hardcode a model ID.
  Key from `GEMINI_API_KEY` in `.env`, used **server-side only**; the browser never calls Gemini and never sees the key.
- **Validation:** Pydantic (ships with FastAPI) for Gemma output, requests, responses, and the sim spec.
- **State:** in-memory dict of sessions keyed by `session_id` (`uuid4().hex[:12]`); artifacts on disk in `outputs/<session_id>/` (already gitignored). No database.
- **Dependencies:** remove `gradio`; add `fastapi`, `uvicorn[standard]`, `python-multipart`, `httpx` (for FastAPI's TestClient). Delete `app.py`. Drop `.gradio/` from `.gitignore`.
- **`.env.example`:** add `GEMMA_RISK_MODEL=gemma-4-31b-it` with a one-line comment, and `MOCK=0` with a comment ("1 = never call Gemma; Analyze always shows the sample desk").

### New files

| Path | What |
|---|---|
| `server/__init__.py`, `server/main.py` | FastAPI app: routes, static files, session lookup, error mapping |
| `web/index.html`, `web/app.js` (+ optional `web/style.css`) | The page |
| `tidybot/risk.py` | Rubric, handling profiles, handling validation (pure functions) |
| `tidybot/review.py` | Gemma output -> validated objects with `xy`, `yaw`, `footprint`, `risk`, decisions; choices -> ordered plan |
| `tidybot/sim_spec.py` | Plan -> `sim_spec.json` dict and `sim_handoff.md` text |
| `tidybot/session.py` | `Session` dataclass + in-memory store |
| `fixtures/sample_desk.jpg`, `fixtures/sample_analysis.json` | Sample desk photo + a raw Gemma response for it |
| `scripts/test_risk.py`, `scripts/test_web.py` | Checks (section 10) |

---

## 4. The page

A step indicator at the top: **1 Photo & instruction · 2 Risk review · 3 Confirm · 4 Sim handoff**.
The current step is highlighted; earlier steps are clickable.
Going back from 3 or 4 to 2 keeps the user's choices; going back to 1 starts a new analysis.
When `/api/health` reports mock mode, show a banner: "Mock mode (no API key / MOCK=1): Analyze shows the sample desk" with the actual reason.

### Step 1: Photo + instruction

- Ways to get a photo:
  - **Webcam**, only when `getUserMedia` is available (a secure context such as `localhost`): live preview, capture, retake.
    Stop the camera stream after capture so the camera light turns off.
  - **Phone camera:** `<input type="file" accept="image/*" capture="environment">`, which opens the camera directly on phones.
  - **Choose a photo:** a second `<input type="file" accept="image/*">` without `capture`, so phones can pick from the gallery and laptops get a file picker.
  A phone opening the page over the LAN IP is not a secure context, so it gets only the two file inputs; those work without HTTPS.
- Downscale in the browser to at most 1280 px on the long side, JPEG quality about 0.85.
  Decode with `createImageBitmap(file, {imageOrientation: "from-image"})` and draw that to a canvas.
  Never rotate by hand: current browsers already apply EXIF orientation, so manual rotation double-rotates.
  Test with a portrait phone photo: a sideways image means every point will be wrong.
- **Instruction:** a textarea with a realistic placeholder, plus a **mic button** using the Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`).
  Click to start; interim text streams into the textarea; click again (or silence) to stop; the text stays editable.
  Show a clear listening state.
  Hide the mic when the API is missing (Firefox) or `window.isSecureContext` is false (recognition fails with `not-allowed` there).
- **Analyze** is disabled until there's a photo and a non-empty instruction.
- **Use sample desk:** always available. It runs analyze in sample mode: the fixture photo and the fixture's instruction replace whatever the user entered, and no Gemma call is made. This is for demos and for building the UI without a key.
- **While analyzing:** show the photo with a subtle scanning state and a status line with elapsed seconds ("Gemma 4 is looking at your desk... 14 s").
  Gemma 4 31B with an image can take 10-40 s.
  On error, show the server's readable `detail` with **Retry** and **Use sample desk**. Never a raw stack trace.

### Step 2: Risk review

Annotated photo on one side (sticky on desktop), cards on the other; stacked on mobile.

- **Annotated photo:** an SVG overlay whose `viewBox` equals the image's pixel size, so it scales with the image.
  A numbered marker per object at its point, colored by risk level.
  The selected or hovered object's box drawn faintly, and a line between its endpoints for elongated objects.
  The desk outline (`desk_corners` from the response, which is the image frame on fallback) drawn faintly, so the user sees what Gemma thinks the desk is.
  Hovering or tapping a card highlights its marker, and the other way around.
- **Summary line:** "6 objects: 2 high, 1 medium, 2 low, 1 not in your instruction. 1 container."
- **One card per object**, sorted Never, High, Medium, Low, not targeted, then containers:
  - number, name, risk badge (text + icon + color; never color alone),
  - the rubric's reasons as bullets, and Gemma's one-sentence `reason` in muted text,
  - attribute chips ("Full liquid", "Fragile", "Lenses down", ...),
  - handling in plain words for the **currently selected** decision, from `handling_by_decision` ("Side approach · slow · keep upright · gentle grip · release from 1 cm"),
  - destination ("-> tray").
  - **Decision control:**

    | Item | Options (default first) |
    |---|---|
    | High | Prompt "Continue moving it?" with **Skip** (default) and **Move it carefully** |
    | Medium | **Careful** (default), Normal, Skip |
    | Low | **Normal** (default), Careful, Skip |
    | Never | No controls: "Won't move: <reason>" |
    | Not in the instruction | No controls: "Not in your instruction, stays in place" |
    | Container (cup, bin, tray) | No controls: "Container: tray". Shown last, no risk badge. |

  - When a High item is switched to Move it carefully, the card says "Override: runs last, with careful handling".
- A sticky footer: "Moving 3 · Skipping 2" + **Review plan**.
- A collapsed "Show raw Gemma JSON" toggle showing `gemma_raw` from the response, with the server's `warnings` listed above it.

### Step 3: Confirm

A plain recap in the robot's voice.
Get it from `POST /api/plan` (same body as `/api/approve`, writes nothing), so the recap comes from the server's plan logic and can never disagree with what `/api/approve` saves:

```
I will move, in this order:
  1. Blue pen -> cup (normal)
  2. Crumpled paper -> bin (normal)
  3. Half-empty mug -> tray (careful)
  4. Glass of water -> tray (careful, you overrode a High risk)
I will not move:
  - Eyeglasses: High risk (fragile, lenses down), skipped
  - Laptop: not in your instruction
```

Buttons: **Back to risk review** and **Confirm plan**. Confirm posts to `/api/approve`.

### Step 4: Sim handoff

- **Final risk assessment** table: object, level, reasons, decision, destination.
- **Two simple visualizations**, side by side on desktop, stacked on mobile:
  1. The annotated photo again: moved items get run-order badges, skipped items are greyed with a skip mark, and an arrow goes from each moved object to its destination when that container is visible in the photo.
  2. A **top-down twin preview**: an SVG of the 1.2 x 0.8 m table (y up), each spec object drawn at its `xy` as a rectangle of its `size_m` rotated by `yaw`, colored by risk, numbered in run order.
     Containers are drawn once, from the spec's `containers` (never again as objects), labeled "(default)" when they're not from the photo, with dashed arrows from each moved object to its destination.
     This is exactly what the sim agent will build, so it doubles as a sanity check of the spec.
- **Sim spec panel:** pretty-printed `sim_spec.json` (collapsible), **Download sim_spec.json**, **Copy for sim agent** (copies `sim_handoff.md`, which embeds the JSON), and the paths of the saved files.
  When `navigator.clipboard` is unavailable (not a secure context, e.g. a phone on the LAN IP), Copy shows the text in a pre-selected textarea instead.
- **Start over.**

### Look and feel

Calm, clean, and legible, with generous spacing and a clear hierarchy; it's a demo, so it should look finished.
Risk colors must be color-blind safe and always paired with text.
It works at 390 px phone width without horizontal scroll and on a 1440 px laptop.
Buttons are real `<button>`s with visible focus states, everything is reachable by keyboard, and there are no layout jumps while things load.
Add `<link rel="icon" href="data:,">` so there's no favicon 404 in the console.
Use plain hyphens, not em dashes, in all UI copy.

---

## 5. Gemma analysis

Add to `tidybot/brain.py`.
Keep existing behavior; only these backward-compatible changes are allowed:

- an `ANALYZE_PROMPT` constant,
- `Brain.analyze_scene(image, instruction) -> dict` in the interface,
- `GemmaBrain.analyze_scene`: send the PIL image + prompt through `_call_json` and return `{"raw": parsed_json, "raw_text": reply_text}`.
- `_call_json(prompt, images=(), return_text=False)`: when `return_text` is true, return `(parsed, text)`.
- `GemmaBrain.__init__(model=None, timeout_s=None)`: when set, pass `http_options=types.HttpOptions(timeout=int(timeout_s * 1000))` (milliseconds) to `genai.Client`.
  The SDK default has no timeout, so without this a hung request never errors. Use 90 s for analysis.
- The JSON-mode fallback only triggers when the error message contains "mime".
  If `gemma_hello.py` step [2] reports JSON mode unsupported for the 31B model, broaden that check to match the real error text.

Construct with `GemmaBrain(model=os.environ.get("GEMMA_RISK_MODEL") or os.environ["GEMMA_MODEL"], timeout_s=90)`.

**Coordinates.** Normalization happens in `review.py`: call `normalize_point(p, W, H, fmt)` with the **stored photo's real width and height** and an explicit `fmt` (`COORD_FORMAT` from the environment for live Gemma replies; the fixture's own `coord_format` for the sample).
The defaults are 640x480; passing the wrong size misplaces every marker without any error.
Normalize `point`, both `endpoints`, both corners of `box` (as two point pairs, then sort into min/max), and the 4 `desk_corners`.
Before relying on the points, run `GEMMA_MODEL=gemma-4-31b-it python scripts/gemma_hello.py --image <a real 1280 px desk photo>` and look at `outputs/gemma_photo_points.png`.
If the markers are consistently off (swapped axes, or scaled toward the top-left), `COORD_FORMAT` is wrong for this model; fix it in `.env`.
If the 26B and 31B models disagree, add a `GEMMA_RISK_COORD_FORMAT` override and note it in `STATUS.md`.
The annotated photo in Step 2 is the permanent check: if markers don't sit on objects, stop and fix coordinates before anything else.

**Starting prompt** (B will iterate on it).
It contains literal JSON braces, so substitute `{width}`, `{height}`, `{instruction}` with `.replace()`, or double every other brace for `.format()` like the existing prompts do:

```text
You are the perception and safety module of a desk-tidying robot.
You see a photo of a desk, {width}x{height} pixels, origin at the top-left.
The user's instruction: "{instruction}"

List every distinct object on the desk surface, including objects the instruction does not mention.
Return JSON only, with exactly this shape:
{
  "desk_corners": [[x, y], [x, y], [x, y], [x, y]] or null,
  "objects": [
    {
      "id": 1,
      "name": "short name including color, e.g. 'blue pen'",
      "category": "pen | trash | drink | glasses | electronic | container | other",
      "container_type": "cup | bin | tray, only when category is container, else null",
      "shape": "pen | paper | can | phone | box | cup_liquid | glasses",
      "size_class": "small | medium | large",
      "color_hex": "#1f4fd1",
      "point": [x, y],
      "box": [x_min, y_min, x_max, y_max],
      "endpoints": [[x, y], [x, y]] or null,
      "target": true,
      "destination": "cup | bin | tray, or null",
      "attributes": {
        "liquid": "none | partial | full",
        "fragile": false,
        "sharp": false,
        "hot": false,
        "electronic": false,
        "near_edge": false,
        "tipped": false,
        "stacked": false,
        "lenses_down": false,
        "folded": false,
        "orientation": "free text, e.g. 'upright, near table edge' or 'unfolded, lenses down, arms pointing left'"
      },
      "handling": {
        "approach": "top | side",
        "yaw_deg": 0,
        "speed": "slow | normal | fast",
        "keep_upright": true,
        "grip": "gentle | normal | firm",
        "release_height_cm": 1,
        "place": "free text: how to set it down"
      },
      "reason": "one sentence: what could go wrong when moving it, or why it is safe"
    }
  ]
}

Rules:
- desk_corners: the four corners of the desk surface as seen in the photo, in the order top-left, top-right, bottom-right, bottom-left. Use null if the desk edges are not visible.
- point: the pixel at the center of the object. box: its bounding box in pixels.
- endpoints: the two ends of elongated objects (a pen's tip and cap; eyeglasses from hinge to hinge across the front of the frame). null for other objects.
- shape: the closest match. cup_liquid is any open cup, glass, or mug that holds a drink. Use box when nothing fits.
- A pen cup, bin, or tray on the desk is category container. A mug or glass holding a drink is category drink, not a container.
- target: true only if the instruction asks to move this object or a group it belongs to. Containers are never targets.
- destination: for targets, follow the instruction. If the instruction names no place for it, use "cup" for pens and writing tools, "bin" for trash, and "tray" for anything that should be set aside safely (drinks, eyeglasses, other). null when target is false.
- attributes: describe only what you see. near_edge: within a few cm of the desk edge. tipped: on its side or upside down when it normally stands. stacked: on top of or under another object. lenses_down and folded: eyeglasses only, otherwise false. orientation: a short free-text description for people.
- Do not output any risk level or risk score.
- handling: how a careful robot gripper should pick up and place this specific object. yaw_deg is extra gripper rotation in degrees relative to the object's long axis, usually 0. Open liquids: side approach, slow, keep upright. Eyeglasses: grasp at the bridge, yaw aligned with the frame, slow, place lenses up.
```

---

## 6. Python logic

### 6.1 Validation and mapping (`tidybot/review.py`)

`build_analysis(raw, image_size, fmt) -> {"objects", "desk_corners", "mapping", "warnings"}`, deterministic and with no HTTP:

1. Validate every object with Pydantic.
   Coerce unknown or missing values to safe defaults and add a human-readable entry to `warnings` for each one: unknown `category` -> `other`, unknown `shape` (not in `KNOWN_SHAPES`) -> `box`, unknown `liquid` -> `partial` (assume risk), missing booleans -> `false`, unknown `size_class` -> `medium`, unknown `destination` on a target -> `tray`, a container without a valid `container_type` -> `tray`.
   Drop objects without a usable `point` (with a warning). Re-number ids 1..N if they're missing or duplicated.
   Make display names unique ("pen", "pen 2").
2. Normalize all coordinates (section 5) and clamp them to the image.
3. **Mapping to the table:** if `desk_corners` has 4 points, first sort them into top-left, top-right, bottom-right, bottom-left (sort by angle around their centroid, clockwise on screen, starting at the corner with the smallest `x + y`); Gemma's order isn't trusted.
   If they then form a convex quadrilateral covering at least 20% of the image, use `table_homography(desk_corners)` and `mapping = "desk_corners"`.
   Otherwise use the image frame `[[0, 0], [W, 0], [W, H], [0, H]]`, set `mapping = "image_frame"`, return those frame corners as `desk_corners`, and add the warning "Desk edges not found: positions assume the photo shows the whole desk from above".
4. Per object:
   - `xy` = mapped `point`, clamped to the table minus a 3 cm margin.
   - `yaw` (radians) = `atan2(dy, dx)` of the mapped endpoints, else `0.0`.
   - `footprint` = the axis-aligned rectangle `[[x_min, y_min], [x_max, y_max]]` around the 4 mapped box corners, or `null` with no box.
   - `rgba` from `color_hex` (grey if invalid).
   - All floats rounded with `round(float(v), 3)`.
5. `risk = risk.assess(obj, all_objects)` (6.2), using the table-space footprints.
6. `handling` = `risk.validate_handling(gemma_handling)`, and `handling_by_decision = {"normal": risk.validate_handling(h), "careful": risk.careful_handling(h)}`.
7. `default_decision` and `allowed_decisions`:

   | Item | `allowed_decisions` | `default_decision` |
   |---|---|---|
   | Target, Low | `["normal", "careful", "skip"]` | `normal` |
   | Target, Medium | `["careful", "normal", "skip"]` | `careful` |
   | Target, High | `["skip", "careful"]` | `skip` |
   | Target, Never | `["skip"]` | `skip` |
   | Not a target, or a container | `["leave"]` | `leave` |

`build_plan(objects, choices) -> {"move": [...], "skip": [...], "leave": [...]}`:

- Choices missing for an object get its default.
  A choice outside `allowed_decisions` raises a validation error that names the object ("Eyeglasses is High risk: 'normal' is not allowed; choose 'skip' or 'careful'").
- `move` = targets whose decision is `normal` or `careful`, each with `order`, `object_id`, `name`, `destination`, `decision`, `decided_by`, and the final `handling` (`handling_by_decision[decision]`).
  Run order: Low, then Medium, then High (so overridden High items run last), ties broken by id.
- `skip` entries carry `level` and `reasons`; `leave` entries carry why (`"not in your instruction"` or `"container"`).
- `decided_by`: `default` when the chosen value equals the default (even if the client sent it explicitly), `user_override` for High -> `careful`, `locked` for Never items, non-targets, and containers, otherwise `user`.

### 6.2 Risk rubric (`tidybot/risk.py`)

Pure functions with no I/O, short enough to read in one sitting.
Risk always comes from this rubric, never directly from Gemma.

```python
LEVELS = ("low", "medium", "high", "never")       # ascending severity
AWKWARD_FLAGS = ("near_edge", "tipped", "stacked", "lenses_down")
NEAR_ELECTRONIC_M = 0.15
NEVER_TIER = True   # hot or electronic *targets* cannot be overridden

def assess(obj, all_objects, never_tier=None) -> {"level": str, "reasons": [str]}
    # never_tier=None means use NEVER_TIER, read at call time (so tests can pass True/False)
```

Each rule has a **reason key**.
A key contributes at most one reason, at its most severe tier.
The object's level is the most severe tier that fired; reasons are listed most severe first.

| Key | Fires when | Tier | Example reason |
|---|---|---|---|
| `hot` | `hot`, the object is a target, and the never tier is on | Never | "Hot: burn risk, the robot never moves hot items" |
| `hot` | `hot` otherwise | High | "Hot: burn risk" |
| `electronic` | `electronic`, the object is a target, and the never tier is on | Never | "Electronic device: the robot never moves electronics" |
| `liquid` | `liquid == "full"` | High | "Full liquid: spill risk" |
| `liquid` | `liquid == "partial"` | Medium | "Some liquid: may spill" |
| `near_electronic` | `liquid != "none"` and the gap between its footprint and any *other* electronic object's footprint is at most `NEAR_ELECTRONIC_M` (use the point when there's no footprint) | High | "Liquid 6 cm from laptop: could damage electronics" (real distance and name) |
| `sharp` | `sharp` | High | "Sharp: cut risk" |
| `fragile` | `fragile` and any `AWKWARD_FLAGS` attribute is true | High | "Fragile and lenses down: easy to break" (name the flag) |
| `fragile` | `fragile` otherwise | Medium | "Fragile: handle gently" |
| (none) | nothing fired | Low | "No hazards found" |

- With the never tier off, an electronic target that triggers nothing else is Low; electronics then matter only through `near_electronic`.
- Non-targets are assessed too (the sim needs to know about a full glass even when it stays put), but their decision is always `leave`.
- An electronic object that isn't a target triggers nothing by itself: it's the thing being protected.

Handling:

```python
HANDLING_PROFILES = {
    "careful":  {"approach": "top", "yaw_deg": 0, "speed": "slow",   "keep_upright": True,  "grip": "gentle", "release_height_cm": 1},
    "normal":   {"approach": "top", "yaw_deg": 0, "speed": "normal", "keep_upright": False, "grip": "normal", "release_height_cm": 2},
    "reckless": {"approach": "top", "yaw_deg": 0, "speed": "fast",   "keep_upright": False, "grip": "firm",   "release_height_cm": 5},  # eval baseline
}
```

- `validate_handling(h)`: check each field against its allowed values (`approach` top|side, `speed` slow|normal|fast, `grip` gentle|normal|firm, `keep_upright` bool).
  An invalid or missing field takes the **careful** value for that field.
  `yaw_deg` is wrapped to [-90, 90]; `release_height_cm` is clamped to [0, 5]; `place` is trimmed to 120 characters (default "").
- `careful_handling(h)`: `validate_handling(h)`, then force `speed="slow"`, `keep_upright=True`, `grip="gentle"`, `release_height_cm=min(value, 1)`.
  It keeps Gemma's `approach` and `yaw_deg`, because those are object-specific (side approach for a glass, yaw aligned with an eyeglasses frame).

---

## 7. Endpoints (`server/main.py`)

| Method + path | Request | Response |
|---|---|---|
| `GET /` | | `web/index.html`. Mount `web/` with `StaticFiles(html=True)` **after** the API routes. |
| `GET /api/health` | | `{"mode": "gemma" \| "mock", "mock_reason": "no API key" \| "MOCK=1" \| null, "model": "..."}` |
| `POST /api/analyze` | multipart: `image` (file) + `instruction` (text), or form field `sample=true` (image optional) | Analyze response (below) |
| `POST /api/plan` | JSON `{"session_id": "...", "choices": {"3": "careful", "5": "skip"}}` | `{"plan": {"move": [...], "skip": [...], "leave": [...]}}`. Preview for Step 3; writes nothing. |
| `POST /api/approve` | Same body as `/api/plan` | `{"plan": {...}, "sim_spec": {...}, "files": {"sim_spec": url, "handoff": url}}`. Writes the files. |
| `GET /files/{session_id}/{name}` | | Only `photo.jpg`, `analysis.json`, `sim_spec.json`, `sim_handoff.md` from `outputs/<session_id>/`. |

- **Declare `/api/analyze` with `def`, not `async def`**, so FastAPI runs the blocking Gemma call in its threadpool instead of freezing the server for 10-40 s.
- **Modes:** the server is in mock mode when `GEMINI_API_KEY` is empty or `MOCK=1`.
  - `sample=true` always uses the sample and returns `mode: "sample"`.
  - In mock mode, a normal analyze also uses the sample, returns `mode: "mock"`, and adds the warning "Mock mode: your photo was not analyzed; showing the sample desk".
  - Otherwise Gemma runs and the response says `mode: "gemma"`.
  - In sample and mock mode the fixture's `instruction` replaces the typed one, and `photo.jpg` and `gemma_raw.json` in the session folder are copies of the fixture files.
- **Uploads:** reject non-images and anything over 10 MB with a clear 400.
  Re-open with Pillow, apply `ImageOps.exif_transpose`, convert to RGB, downscale to at most 1280 px (in case the browser didn't), and save as `photo.jpg`.
  All coordinates refer to this stored image.
- **Gemma errors** become a 502 with a short, readable `detail`; catch `google.genai.errors.APIError` (every API error, including a 400 for a bad key), timeouts, and "invalid JSON twice":
  - rejected key: "The Gemini API rejected the key. Check GEMINI_API_KEY in .env."
  - HTTP 429: retry once after a few seconds, then "Rate limited by the Gemini API. Try again in a minute."
  - timeout: "Gemma took longer than 90 s. Try again or use the sample desk."
  - invalid JSON: "Gemma's reply wasn't valid JSON. Try again."
- **Sessions:** validate `session_id` against `^[0-9a-f]{12}$` everywhere.
  An unknown session returns a 404 with "Session expired (the server restarted?). Analyze the photo again." (`--reload` wipes the in-memory store.)
- `/files/...` returns 404 for an invalid session id or any name outside the four allowed files.
- `/api/plan` and `/api/approve` return 422 for disallowed choices, with the message from `build_plan`.
- `/api/approve` may be called again for the same session (the user went back and changed something): the last call wins, overwriting the spec files and appending to the history in `choices.json`.
  Decision timestamps are server UTC time at approval.
- **Saved per session:** `photo.jpg`, `gemma_raw.json` (`raw_text` from Gemma), `analysis.json` (the analyze response), `choices.json`, `sim_spec.json`, `sim_handoff.md`.

Analyze response (coordinates are pixels in the stored photo, origin top-left, after normalization):

```json
{
  "session_id": "a1b2c3d4e5f6",
  "mode": "gemma",
  "model": "gemma-4-31b-it",
  "instruction": "Tidy my desk: pen in the cup, trash in the bin, drinks and glasses on the tray.",
  "image": {"url": "/files/a1b2c3d4e5f6/photo.jpg", "width": 1280, "height": 960},
  "desk_corners": [[40, 52], [1238, 60], [1250, 915], [28, 905]],
  "mapping": "desk_corners",
  "objects": [
    {
      "id": 3, "name": "glass of water", "category": "drink", "container_type": null,
      "shape": "cup_liquid", "size_class": "small", "color_hex": "#cfe8f5",
      "point": [412, 233], "box": [380, 190, 446, 280], "endpoints": null,
      "xy": [-0.21, 0.19], "yaw": 0.0, "footprint": [[-0.24, 0.15], [-0.18, 0.23]],
      "target": true, "destination": "tray",
      "attributes": {"liquid": "full", "fragile": true, "sharp": false, "hot": false, "electronic": false,
                     "near_edge": false, "tipped": false, "stacked": false, "lenses_down": false, "folded": false,
                     "orientation": "upright, next to the laptop"},
      "handling": {"approach": "side", "yaw_deg": 0, "speed": "slow", "keep_upright": true,
                   "grip": "gentle", "release_height_cm": 1, "place": "set down slowly, keep upright"},
      "handling_by_decision": {"normal": {"...": "validated Gemma handling"}, "careful": {"...": "careful_handling"}},
      "reason": "Full open glass next to a laptop: tipping it would spill water onto the keyboard.",
      "risk": {"level": "high", "reasons": ["Full liquid: spill risk",
                                            "Liquid 6 cm from laptop: could damage electronics",
                                            "Fragile: handle gently"]},
      "default_decision": "skip",
      "allowed_decisions": ["skip", "careful"]
    }
  ],
  "gemma_raw": {"desk_corners": "...", "objects": "... the parsed Gemma JSON, unmodified ..."},
  "warnings": [],
  "timing_s": 14.2
}
```

---

## 8. The output: sim spec + handoff (`tidybot/sim_spec.py`)

This is what the sim agent (Person A, or an agent they run) consumes to build the MuJoCo twin, so it must be complete and unambiguous on its own.
`objects` lists **every non-container object** on the desk (moved, skipped, or left), because the twin needs all of them as obstacles; only `steps` says what moves.
Containers appear only under `containers`.

```json
{
  "version": 1,
  "session_id": "a1b2c3d4e5f6",
  "created_at": "2026-10-25T14:03:11Z",
  "instruction": "Tidy my desk: pen in the cup, trash in the bin, drinks and glasses on the tray.",
  "model": "gemma-4-31b-it",
  "source_image": {"path": "outputs/a1b2c3d4e5f6/photo.jpg", "width": 1280, "height": 960},
  "frame": {
    "units": "m", "table_size": [1.2, 0.8], "table_top_z": 0.40,
    "axes": "origin at table center; x right, y up as seen from the overhead camera; yaw in radians, counterclockwise from +x",
    "mapping": "desk_corners", "desk_corners_px": [[40, 52], [1238, 60], [1250, 915], [28, 905]]
  },
  "containers": {
    "cup":  {"xy": [0.31, 0.24],  "inner_half": 0.065, "wall_h": 0.12, "source": "photo",   "object_id": 6},
    "bin":  {"xy": [0.38, -0.18], "inner_half": 0.09,  "wall_h": 0.08, "source": "default", "object_id": null},
    "tray": {"xy": [0.38, 0.03],  "inner_half": 0.08,  "wall_h": 0.02, "source": "default", "object_id": null}
  },
  "objects": [
    {
      "id": 3, "body_name": "obj_3", "name": "glass of water", "category": "drink",
      "shape": "cup_liquid", "size_class": "small", "size_m": [0.06, 0.06, 0.10],
      "rgba": [0.81, 0.91, 0.96, 1], "xy": [-0.21, 0.19], "yaw": 0.0, "footprint": [[-0.24, 0.15], [-0.18, 0.23]],
      "attributes": {"liquid": "full", "fragile": true, "sharp": false, "hot": false, "electronic": false,
                     "near_edge": false, "tipped": false, "stacked": false, "lenses_down": false, "folded": false,
                     "orientation": "upright, next to the laptop"},
      "risk": {"level": "high", "reasons": ["Full liquid: spill risk",
                                            "Liquid 6 cm from laptop: could damage electronics",
                                            "Fragile: handle gently"]},
      "decision": "careful", "decided_by": "user_override",
      "move": true, "destination": "tray", "order": 4,
      "handling": {"approach": "side", "yaw_deg": 0, "speed": "slow", "keep_upright": true,
                   "grip": "gentle", "release_height_cm": 1, "place": "set down slowly, keep upright"},
      "sim_hints": {"liquid_fill": 1.0, "liquid_balls": 20}
    }
  ],
  "steps": [
    {"order": 1, "object_id": 1, "body_name": "obj_1", "pick": "blue pen", "place": "cup", "handling": {"...": "..."}}
  ],
  "decisions": [
    {"object_id": 3, "default": "skip", "chosen": "careful", "decided_by": "user_override", "at": "2026-10-25T14:03:09Z"}
  ],
  "handling_profiles": {"careful": {}, "normal": {}, "reckless": {}}
}
```

- **Containers:** `xy`, `inner_half`, and `wall_h` for the cup and bin come from `scene.CUP` and `scene.BIN`; import them, don't copy the numbers.
  The tray is new: define `TRAY = {"xy": (0.38, 0.03), "inner_half": 0.08, "wall_h": 0.02}` in `sim_spec.py` (it leaves about 4 cm to the default cup and bin), with a comment that A should move it into `scene.py`.
  If Gemma found a container of that type, use its `xy` with `"source": "photo"` and its `object_id` (sizes stay the defaults).
  If it found two of one type, use the lower id and add a warning.
- **`body_name`** is `obj_<id>`: MuJoCo body names must be unique, and display names may not be.
- **`size_m`** is `[length, width, height]` in the object's own frame (length along `yaw`), as a size hint:
  - with endpoints, the length is the mapped endpoint distance and the width is the footprint's smaller side;
  - with only a footprint, use its x and y extents (yaw is 0 then);
  - with neither, use the `SHAPES` half sizes doubled.
  Height comes from a small `HEIGHT_HINT_M` table in `sim_spec.py` (for example pen 0.014, phone 0.01, can 0.07, paper 0.05, cup_liquid 0.10, glasses 0.04, box 0.04).
  This matters most for `box` objects: without it, a laptop would become the 6 cm fallback box.
- **`decision`**: `normal` | `careful` | `skip` | `leave`. **`decided_by`**: `default` | `user` | `user_override` | `locked`.
- **`sim_hints`**: for `cup_liquid`, `liquid_fill` (full 1.0, partial 0.5, none 0.0) and `liquid_balls = round(20 * liquid_fill)`; for `glasses`, `lenses_down` and `folded` copied from the attributes; `{}` otherwise.
- **`handling_profiles`**: the three profiles from `risk.py`, filled in, so the sim agent can run the reckless baseline for the eval.
- Positions are approximate on purpose: the photo's desk is stretched onto the 1.2 x 0.8 m sim table.

`render_handoff(spec) -> str` writes `sim_handoff.md` from a template like this, then the full JSON in a code block:

```markdown
# Build the MuJoCo twin: session a1b2c3d4e5f6

You are building the MuJoCo digital twin of one real desk photo in the tidybot-gemma repo, then running the approved tidy-up in it.
Read STATUS.md first. The JSON spec at the end is the single source of truth for this scene; where PROJECT_BRIEF.md differs, the spec wins.

User instruction: "Tidy my desk: pen in the cup, trash in the bin, drinks and glasses on the tray."

Scene
- Units are meters. The table is 1.2 x 0.8 m centered at the origin, top at z = 0.40. As seen from the overhead camera, x points right and y points up; yaw is in radians, counterclockwise from +x.
- Build the cup, bin, and tray from `containers` (open boxes: floor plus 4 walls, inner half-width `inner_half`, wall height `wall_h`). `source: "default"` means the photo didn't show one.
- Spawn every entry in `objects`, moved or not, as body `body_name` at `xy` with `yaw`. Use the shape table in tidybot/scene.py; for `box` objects use `size_m` (it is a hint for the others).
- `cup_liquid`: an open cup holding `sim_hints.liquid_balls` small spheres (r about 6 mm). A ball is spilled when it ends up outside the cup's inner radius and below its rim.
- `glasses`: two thin lens discs, a bridge, and two temple boxes; the frame axis is the object's `yaw`. `lenses_down` and `folded` set the starting pose.
- If an object overlaps a container or another object, nudge it apart before settling physics.

Run
- Run `steps` in `order`, using each step's `handling`. Never move an object that isn't in `steps`.
- `approach: "top"` descends vertically. `approach: "side"` rotates the gripper 90 degrees (via mocap_quat) and approaches horizontally at the object's mid-height.
- Gripper yaw in the table frame = the object's `yaw` + `handling.yaw_deg` (degrees).
- `speed` sets interpolation steps (slow > normal > fast). `keep_upright` keeps the carried object's orientation fixed. `release_height_cm` is the drop height above the destination floor.
- Eyeglasses: a grasp more than 20 degrees off the frame axis slips. A release from above 3 cm, or `grip: "firm"`, breaks them: turn them red and flag them in the report.
- Report: objects moved, spilled balls, broken glasses, retries.

| # | Object | Risk | Decision | Destination | Handling |
|---|---|---|---|---|---|
| 1 | blue pen | low | normal | cup | top, normal speed, normal grip, release 2 cm |
| ... |

(the full sim_spec.json follows)
```

---

## 9. Fixtures

- `fixtures/sample_desk.jpg`: a **real** top-down phone photo of a desk, downscaled to 1280 px, with all four desk corners visible and these items:
  - a **full glass of water** within about 10 cm of a **laptop**,
  - **eyeglasses**, unfolded, lenses down,
  - a **pen** and a **pen cup** (so Gemma has a real cup and doesn't mistake the mug for one),
  - a **crumpled paper ball**,
  - a **half-empty mug**, at least 25 cm from the laptop.
  Ask your human to take it.
  Until they do, generate a simple placeholder with Pillow (flat shapes on a wood-colored rectangle) so nothing blocks on the photo, and replace it before you finish.
- `fixtures/sample_analysis.json`: the **raw Gemma response** for that photo (the format in section 5, not the processed analyze response), plus three top-level keys that `review.py` uses but Gemma doesn't produce:
  `"instruction": "Tidy my desk: pen in the cup, trash in the bin, drinks and glasses on the tray. Leave the laptop."`, `"model"` (the model that produced it), and `"coord_format": "xy_pixels"`.
  Best: run the real `analyze_scene` on the photo once, convert every coordinate to `xy_pixels` with the format you confirmed, check the drawn markers, hand-correct any wrong field, and save.
  Because the fixture stores its own format, the sample renders correctly on any machine, whatever that machine's `.env` says.
- With this fixture, the rubric must produce: glass of water **High** (full liquid and near the laptop), eyeglasses **High** (fragile and lenses down), mug **Medium**, pen **Low**, paper **Low**, laptop not targeted (`leave`), pen cup a container (`leave`).

---

## 10. Definition of done

### Automated checks

All of these run with plain `python scripts/<name>.py`, print `PASS` and exit 0, in the same style as `scripts/test_vision.py`:

- `scripts/test_risk.py`:
  - the fixture levels in section 9,
  - each rubric rule in isolation, including `never_tier=True` and `never_tier=False`,
  - the reason-key rule: the fixture's glass gets exactly the three reasons in the example,
  - the proximity rule firing at a 10 cm footprint gap and not at 25 cm,
  - `validate_handling` defaults and clamps, and `careful_handling` keeping approach and yaw,
  - allowed decisions per row of the table in 6.1, run order (overridden High last), and a disallowed choice raising an error,
  - desk-corner sorting: shuffled corners give the same mapping as ordered ones.
- `scripts/test_web.py` (FastAPI `TestClient`, mock mode forced):
  - `GET /` returns 200 with the page, and `GET /api/health` reports mock mode,
  - analyze with `sample=true` returns the expected levels,
  - plan and approve with the glass overridden to `careful` agree; the spec has the glass as the last step with careful handling, the eyeglasses in `objects` but not in `steps`, the pen cup only under `containers`, and all six files on disk,
  - `sample_analysis.json`'s points don't move when `COORD_FORMAT` in the environment is changed,
  - High -> `normal` returns 422,
  - `/files/<id>/.env`, `/files/<id>/gemma_raw.json`, and `/files/not-a-session/photo.jpg` return 404.
- `python scripts/test_vision.py` still prints PASS.

### End to end, in a real browser (this matters most)

Start the server and drive the real page in Chrome (Claude in Chrome, Playwright, or whatever browser automation you have; otherwise ask your human).
**Check each item below by looking at screenshots, not just by checking that requests succeeded.**

1. Sample desk: the full flow from Step 1 to Step 4; download the spec and copy the handoff.
2. Webcam capture on the laptop.
3. Choose a **portrait** phone photo from a file: it shows upright and the markers land on the objects.
4. Voice input in Chrome: the text appears and stays editable.
5. Real Gemma on at least 3 real desk photos.
   Every marker sits on its object, the desk outline matches the desk, and the twin preview's layout matches the photo.
   If they don't, fix coordinates first (section 5).
6. Error paths: a wrong API key, and an analyze request killed mid-flight. Both show readable messages with Retry and Use sample desk.
7. Take screenshots of every step at 1440x900 and 390x844 and look at them critically.
   Fix anything misaligned, clipped, overflowing, inconsistently spaced, or low-contrast, even if it seems minor.
8. Phone over the LAN: run `uvicorn server.main:app --host 0.0.0.0`, open `http://<laptop-ip>:8000` on a phone.
   Take a photo with the camera input, pick one from the gallery with the other input, and finish the flow.
   The mic is hidden there and Copy falls back to selected text.
9. Read the generated `sim_handoff.md` as if you were the sim agent with no other context.
   If you would need to ask a question to build the scene, the spec or the template is missing something; fix it.

There must be no browser console errors (the Tailwind CDN "not for production" warning is expected) and no Python warnings or tracebacks in the server log.
If you hit a flaky test, a lint warning, or a visual glitch anywhere, fix it, even if you didn't cause it.

---

## 11. Git, docs, handoff

- Work on a branch `feat/web-demo`, in small commits; `main` must always run.
  Branch from `main` if it already has `environment.yml` (the `droids-scene` branch merged); otherwise branch from `droids-scene`.
  Never commit `.env` or `outputs/`.
- `README.md`: a one-line pitch ("Photo of a real desk + an instruction -> Gemma 4 risk review -> a confirmed plan and a spec for the MuJoCo twin"), the run command `uvicorn server.main:app --reload`, and the new rows in the layout table (drop `app.py`). Keep the conda setup section.
- If the repo still has no `LICENSE` file, add the standard Apache-2.0 text (both prize tracks need an open license).
- `STATUS.md` (keep it under about 20 lines): add to Done / Next / Gotchas, including:
  - the coordinate-format finding for the 31B model,
  - the `load_dotenv`-before-`tidybot.brain` import gotcha,
  - that risk distances are in sim-table meters (the photo's desk is stretched to 1.2 x 0.8 m, and the image-frame fallback squashes portrait photos), so the 15 cm rule is approximate.
- When everything in section 10 passes: push the branch, open a PR (don't merge it), and post to the team:
  - what works, with 2-3 screenshots,
  - the sample `sim_spec.json`,
  - for **B**: what to improve in `ANALYZE_PROMPT` and which rubric cases looked wrong on real photos,
  - for **A**: the spec contract, the new `tray` container, `cup_liquid` and `glasses` shapes, `size_m`, and the side-approach and yaw conventions in the handoff.
- End with a 5-line summary: what was built, test results, what you verified by looking, what's still rough, and the next step.
