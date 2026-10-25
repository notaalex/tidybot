# E2E demo contract (shared by every agent in the build)

This file is the shared contract for the multi-agent build of the end-to-end demo.
Where it conflicts with `prompts/web-demo.md` or `PROJECT_BRIEF.md`, this file wins.
Read `STATUS.md` first for gotchas, but do not edit `STATUS.md`, `README.md`, or `PROJECT_BRIEF.md`: the orchestrator updates them.

## 1. What we're building

A local website for people who find a messy desk hard to deal with (including people with motor or visual disabilities):

1. **Photo + instruction:** take or upload a photo of a real desk; type or **speak** the instruction.
2. **Risk review:** Gemma 4 identifies every object, its risk attributes, and how to handle it; a Python rubric (never Gemma) assigns Low / Medium / High / Never; High items are skipped by default and the user is asked "Continue moving it?" (Skip / Move it carefully), by click or by voice.
3. **Confirm:** a plain-language recap, read aloud on request ("I will move ..., I will not move ...").
4. **Sim handoff:** the final risk table, a plan visualization, and `sim_spec.json` + `sim_handoff.md`.
5. **Run in sim:** the spec builds a MuJoCo digital twin in the Triton Droids onboarding scene (Panda arm on a wood table); the Panda moves each approved object using its handling profile, Gemma 4 locates each object and checks each step (retry up to 2 times), the page shows a live video and step log, then a report (moved, skipped, spilled liquid balls, broken items, retries, GIF).

```
photo + instruction (voice or text)
  -> Gemma 4: objects, boxes, attributes, handling, desk corners (JSON)
  -> Python: validate, normalize points, map to the sim workspace, risk rubric, defaults
  -> risk review (High = Skip by default; voice or click) -> confirm (read aloud)
  -> sim_spec.json -> Sim.from_spec -> robot loop (Gemma locate -> Panda pick/place with handling -> Gemma check)
  -> live view (MJPEG + SSE) -> report + GIF
```

## 2. Sources of truth

- `prompts/web-demo.md`: full spec for steps 1-4 (page, Gemma prompt, rubric, review logic, endpoints, sim spec, fixtures, tests).
  Section 6 of this file lists what changes.
- `git show main:PROJECT_BRIEF.md`: the original brief, background only.
  Its Gradio UI, floating gripper, `assets/desk.xml` frame, and corner clicking are superseded.
- The working copy of `PROJECT_BRIEF.md` holds "new direction" notes (weld grasp, handling profiles, sim consequences); section 5 below already includes what you need from it.
- The onboarding repo `~/Desktop/simulation` (read-only): `task2/ik_planner.py` is a working damped-least-squares IK for this exact scene; port it, don't import across repos.

## 3. Environment

- Python: `/opt/anaconda3/envs/tidybot/bin/python` (conda env `tidybot`, Python 3.11, MuJoCo 3.3.4). `pip install` into that env if you add a dependency, and add it to `requirements.txt`.
- Branch `feat/e2e-demo` is checked out. **Don't commit, switch branches, stash, or reset.** The orchestrator commits.
- Other agents edit the same working tree at the same time. Only edit files you own (section 7). Never revert or reformat someone else's changes.
- Load the droids scene by **absolute path** (`scene.DROIDS_DIR / ...`): a relative path doubles its included texture paths and fails.
- `.env` has a working `GEMINI_API_KEY`. Never print it, log it, or send it to the browser. Call `load_dotenv()` before importing `tidybot.brain` (it reads `COORD_FORMAT` at import time).
- **Gemma facts verified on 2026-10-25:**
  - `gemma-4-26b-a4b-it` (`GEMMA_MODEL`) works, about 5 s per image call.
  - `gemma-4-31b-it` returned 500 / 503 "high demand" twice. On 500 / 503 / 429: retry once after a short backoff, then fall back to `GEMMA_MODEL` and add a warning naming the model actually used.
  - Gemma 4 returns points as **`[x, y]` normalized to 0-1000** (`COORD_FORMAT=xy_1000`, 1.6 px mean error on the test image). Always call `normalize_point(p, W, H)` with the real image size.
- Real desk photos from the human are in `fixtures/photos/`. Use them for real-Gemma checks.
  Right now there is one: `desk_screenshot.png` (1362 x 1016, a hackathon table). It is **angled, not top-down**, the desk's near edge runs off the bottom of the frame, the background (floor, chairs, people's legs) fills the top strip, and it holds about 14 objects: chip bags (Doritos, Fritos, Ruffles, one more), a granola bar, foil and wrapper scraps, an **open water bottle with some water** (its blue cap lies separately), **two phones**, two X stickers and a SpaceX sticker, and a **laptop** in the top-right corner. Design for photos like this one, not only for ideal top-down shots.
- Rendering on this Mac works with the default backend (it prints a harmless `ARB_clip_control` warning). `MUJOCO_LOG.TXT` is gitignored.
- Chrome is installed: headless screenshots work with `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --screenshot=out.png --window-size=390,844 --hide-scrollbars http://localhost:PORT/`. If Claude-in-Chrome tools are reachable via ToolSearch, you may use them for interactive checks.
- Ports: the web agent uses 8010, the integration agent 8020, so servers don't collide. Stop every server and background process you start before you finish.
- Look at every image you produce (Read the PNG). Report numbers, not impressions.

## 4. Sim frame (import from `tidybot/scene.py`, never copy numbers)

| Constant | Meaning |
|---|---|
| `TABLE` | `{"half": (0.8, 0.575), "top_z": 0.76}`: the onboarding wood table, centered at the origin |
| `TABLE_Z` | table top height, 0.76 |
| `ARM_BASE_XY` | Panda base at (-0.5, 0.0); the arm reaches toward +x |
| `WORKSPACE` | `{"x": (-0.20, 0.25), "y": (-0.25, 0.25)}`: the rectangle the photographed desk maps onto (reachable top-down, from an IK sweep) |
| `CUP`, `BIN`, `TRAY` | default containers (`xy`, `inner_half`, `wall_h`), in the reachable strips beside the arm, outside `WORKSPACE` |
| `SHAPES` | primitive per shape; the sim agent adds `cup_liquid` and `glasses` |

- `real2sim.table_homography(corners_px)` already maps the 4 photo corners (TL, TR, BR, BL) onto `WORKSPACE`; `map_points(H, pts)` applies it.
- As seen from the overhead camera: image right = +x, image up = +y.
- The sim agent may tune `WORKSPACE` and container positions after physics tests; consumers pick the change up automatically.

## 5. Sim behavior (sim agent)

- **Scene:** `assets/droids/tidybot_scene.xml`, a new file next to the copied onboarding files (don't edit those).
  Same look as `DropCubeInBinEnv.xml`: floor, wood table, Panda at `ARM_BASE_XY`, no cube or onboarding bin.
  Add an `overhead` camera that sees `WORKSPACE` plus all three containers, and keep the onboarding `fixed` camera for the live view.
- **Objects from the spec:** every entry in `spec["objects"]`, at `xy` with `yaw`, from `SHAPES`; containers from `spec["containers"]`.
  - `cup_liquid`: an open cup holding `sim_hints.liquid_balls` small spheres (r about 6 mm). Spilled = a ball outside the cup's inner radius and below its rim.
  - `glasses`: two lens discs, a bridge, two temples; `sim_hints.lenses_down` sets the start pose. Grasp yaw error > 20 degrees from the frame axis -> slip; release height > 3 cm or `grip == "firm"` -> broken (turn it red, report it).
  - Nudge overlapping objects apart before settling.
  - **Crowding:** a real desk is much bigger than `WORKSPACE` (the sample photo's ~1.5 m desk maps onto 0.45 m), so twins of real photos are crowded. Scale primitive sizes down when needed (never below 0.5x), then nudge apart. Every object that might be picked must fit the Panda's grasp (at most about 7 cm across the grasp axis).
  - Shapes the sim must handle well for the sample photo: flat chip bags and wrappers (`box` / `paper`), an open bottle with water (`cup_liquid`, taller and narrower than a mug), phones and a laptop (`phone`, `box`; never moved, they are obstacles).
- **Arm:** port the onboarding IK into `tidybot/arm.py`. Drive the Panda's position actuators along the planned joint trajectories.
- **Grasp:** a MuJoCo weld equality constraint between the Panda `hand` and the object, activated at grasp (set its relative pose in `eq_data` at that moment), deactivated at release, so speed and tilt really affect the contents. Close the fingers visually. Fallback if welds misbehave: kinematic attach that also copies the hand velocity into the object's `qvel`.
- **Handling profile** (`spec["steps"][i]["handling"]`, already validated):
  - `speed` slow | normal | fast -> trajectory duration and acceleration.
  - `keep_upright` true -> Cartesian path with the hand orientation held fixed; false -> plain joint-space interpolation (the hand may tilt).
  - `approach` top | side -> top-down grasp, or hand rotated 90 degrees approaching horizontally at the object's mid-height (fall back to top with a logged warning if IK fails).
  - `yaw_deg` -> hand yaw about z. `grip` gentle | normal | firm -> finger force. `release_height_cm` -> height above the container floor or tray at release.
- **Failure injection:** `slip_prob` (default 0.2): a pick randomly fails to attach, so Gemma's check and the retries matter.
- **Public API** (the server depends on exactly this):

```python
class Sim:
    @classmethod
    def from_spec(cls, spec: dict, slip_prob=0.2, seed=0, on_frame=None, frame_every=...) -> "Sim"
        # on_frame(rgb uint8 HxWx3 from the live camera) is called during motion, about 20-30 times per sim second
    def render(self, camera="overhead", w=640, h=480) -> np.ndarray
    def render_depth(self, camera="overhead", w=640, h=480) -> np.ndarray
    def pick(self, xyz, handling) -> bool          # for logs only; success is judged by the brain
    def place(self, container: str, handling) -> None
    def gt_objects(self) -> list                    # [{"id", "name", "xy", "z", ...}]
    def gt_in_container(self, name, container) -> bool
    def metrics(self) -> dict                       # {"spilled_balls": int, "total_balls": int, "broken": [names]}

# tidybot/agent.py
def run_episode(sim, brain, spec, on_event=lambda e: None, max_retries=2) -> dict  # the report
```

- **Events** passed to `on_event`, in order:
  `{"type": "step", "order": n, "object_id": id, "text": "Moving blue pen -> cup", "status": "running" | "ok" | "retry" | "failed", "reason": "...", "attempt": k}`, then `{"type": "done", "report": {...}}`.
- **Report:** `{"moved": [...], "skipped": [...], "left": [...], "spilled_balls": int, "total_balls": int, "broken": [...], "retries": int, "steps": [per-step attempts with points, success, reason], "gemma_calls": int, "wall_time_s": float}`.
- **Brain for the loop** (`tidybot/brain.py`): `locate(image, name)` and `check(before, after, step)` for `GemmaBrain` (prompts in this file, `xy_1000` points), and a `MockBrain(sim)` that answers from ground truth (projected points + ~3 px noise; `check` uses `gt_in_container`).
- **Threading:** the server will create the `Sim` and run the episode inside one worker thread, and the MJPEG endpoint only reads JPEG bytes that thread produced. Verify that creating and rendering a `Sim` inside a `threading.Thread` works on this Mac.
- **Checkpoints** (`scripts/test_sim.py`, prints PASS, exits 0): spec -> twin renders (overhead + fixed PNGs) with every object visible; careful handling moves the full cup with 0 spilled balls; the reckless profile spills at least 5 (report the real numbers if not); a full `run_episode` with `MockBrain` and `slip_prob=0.2` finishes with visible retries; a GIF is saved.

## 6. Changes to `prompts/web-demo.md` (web agent)

- **Out of scope list (section 1):** the sim, robot loop, live video, SSE, and report are now in scope, but they are built by the sim and integration agents. Step 4 must leave room for a "Run in sim" button.
- **Frame (sections 2, 6.1, 8):** forget the 1.2 x 0.8 table at z = 0.40. Map with `real2sim.table_homography` (it targets `scene.WORKSPACE`); clamp `xy` to `WORKSPACE` minus a 3 cm margin.
  `sim_spec.frame` = `{"units": "m", "scene": "assets/droids/tidybot_scene.xml", "table_top_z": TABLE_Z, "workspace": WORKSPACE, "arm_base_xy": ARM_BASE_XY, "axes": "...", "mapping": ..., "desk_corners_px": ...}`.
  The tray default is `scene.TRAY` (no `TRAY_DEFAULT_XY` in `sim_spec.py`). The twin preview draws the whole table, the workspace rectangle, the arm base, and the three containers.
- **Branch (section 11):** `feat/e2e-demo`, no commits, no PR, no team post: report back to the orchestrator instead.
- **Model:** follow the fallback rule in section 3. `.env.example` gets `COORD_FORMAT=xy_1000` with the comment "verified for Gemma 4 on the Gemini API".
- **Partial desks (section 5 prompt, 6.1 mapping):** change the `desk_corners` rule to: the four corners of the visible desk surface region, in order TL, TR, BR, BL; where the desk extends past the image border, use the point where its edge meets the border (for example the image's bottom corners); null only if no desk edge is visible at all.
  Background above the desk's far edge (floor, chairs, people) must not be inside the quadrilateral.
- **Real-scale distances (sections 5, 6.2):** add `"desk_size_m": [width, depth]` to the prompt (Gemma's estimate of the real visible desk surface, using known object sizes such as phones and laptops; null if unsure; default `[1.2, 0.6]` with a warning).
  The rubric's proximity rule (`NEAR_ELECTRONIC_M`) must use **real-world** distances: compute gaps on footprints scaled from workspace meters back to real meters (x by `desk_w / workspace_w`, y by `desk_d / workspace_d`), and use the real distance in the reason text.
  Store `desk_size_m` and the scale in the analysis and in `sim_spec.frame`.
- **Open-liquid rule (added by the human after the web agent started; the integration agent must make sure it is implemented everywhere):**
  - Prompt: add `"open": true | false` to `attributes` ("true when the object holds or can hold liquid and has no cap or lid on it, e.g. an uncapped bottle, a glass, a mug").
  - Validation: a missing or invalid `open` on an object whose `liquid` is not `"none"` becomes `true` (assume risk), with a warning; otherwise `false`.
  - Rubric: **High** when `liquid != "none"` and `open` -> reason "Open container with liquid (no cap or lid): spill risk". This sits next to "Full liquid: spill risk"; the liquid attribute still contributes only one reason, at its most severe tier. **Medium** for `liquid == "partial"` only when the container is closed.
  - The human's ground truth for the sample photo: **the uncapped water bottle is High**. `test_risk.py` asserts that, plus open/closed cases in isolation; `sim_spec` passes `open` through in `attributes`, and the risk review shows an "Open, no cap" chip.
- **Fixtures (section 9):** the real photo `fixtures/photos/desk_screenshot.png` becomes `fixtures/sample_desk.jpg` (JPEG, 1280 px long side).
  Sample instruction: "Tidy my desk: trash in the bin, the water bottle and my phones on the tray. Leave the laptop and the stickers."
  Generate `fixtures/sample_analysis.json` by running the real `analyze_scene` on it, draw the markers and look at them, and hand-correct only fields that are clearly wrong (note each correction in a top-level `"notes"` key). Do not invent objects that aren't in the photo.
  The section 9 expected levels (glass, eyeglasses, mug, pen, paper) don't apply to this photo. Instead `test_risk.py` asserts the levels the rubric actually produces on the sample (expect the phones as targets -> Never, the uncapped water bottle -> High, wrappers and bags -> Low, laptop and stickers -> leave) and covers every rubric rule, including the High paths, with small synthetic objects in code.
  `test_web.py` exercises the High -> careful override and High -> normal 422 through a synthetic raw analysis put into the session store from the test (not through a hidden endpoint), and the sample flow through `sample=true`.
- **Accessibility (new, required):**
  - A **Voice mode** toggle in the header (off by default, remembered in `localStorage`). When on:
    the page reads out each step's key content with `speechSynthesis` (the analysis summary, each High item's "Continue moving it?" prompt, the confirm recap), and after each question it listens with the Web Speech API for an answer: "skip" / "carefully" or "move it" in Step 2, "confirm" / "go back" in Step 3, "run" in Step 4.
    Show what it heard; buttons always work too. Hide voice features gracefully when the APIs are missing.
  - A "Read aloud" button on the Step 3 recap even when voice mode is off.
  - `aria-live="polite"` status regions, focus moves to each step's heading on step change, hit targets at least 44 px, visible focus rings, `prefers-reduced-motion` respected, labels on every control, contrast at least WCAG AA.

## 7. File ownership

| Owner | Files |
|---|---|
| **web** | `server/`, `web/`, `tidybot/risk.py`, `tidybot/review.py`, `tidybot/sim_spec.py`, `tidybot/session.py`, `fixtures/sample_desk.jpg`, `fixtures/sample_analysis.json`, `scripts/test_risk.py`, `scripts/test_web.py`, `requirements.txt`, `.env.example`, `.gitignore`, delete `app.py`; in `tidybot/brain.py` only `ANALYZE_PROMPT`, `Brain.analyze_scene`, `GemmaBrain.analyze_scene`, and the model-fallback helper |
| **sim** | `assets/droids/tidybot_scene.xml`, `tidybot/scene.py` (keep the section 4 constant names), `tidybot/sim.py`, `tidybot/arm.py`, `tidybot/agent.py`, `scripts/test_sim.py`, `scripts/run_agent.py`; in `tidybot/brain.py` only `LOCATE_PROMPT`, `CHECK_PROMPT`, `GemmaBrain.locate`, `GemmaBrain.check`, `MockBrain` |
| **nobody** (phase 1) | `assets/desk.xml`, `assets/droids/` onboarding files, `tidybot/vision.py`, `tidybot/real2sim.py`, `scripts/test_vision.py` (must keep passing), `scripts/gemma_hello.py`, `scripts/eval.py`, `README.md`, `STATUS.md`, `PROJECT_BRIEF.md`, `prompts/` |

`tidybot/brain.py` is shared: re-read it right before each edit, edit only your own functions with small `Edit` calls, and never rewrite the whole file.

## 8. Done means

- Every check script you own prints `PASS` and exits 0, and `scripts/test_vision.py` still passes.
- You looked at your screenshots or renders and fixed anything that looks off.
- No Python warnings or tracebacks in normal runs (except the known `ARB_clip_control` line).
- Your final answer lists: what works with numbers, files changed, check results, image paths, known gaps, and anything another agent must know.

## 9. Round 2 (human feedback after the first live test)

The human tested the site and asked for the changes below. Sections 1-8 still hold except where this section changes them.

### 9.1 What the human asked for
1. Free-form instructions must work, e.g. **"move the Ruffles bag next to the Fritos"**. Destinations are no longer only the cup, bin, or tray. That exact voice task failed and must not fail.
2. **No stacking unless the instruction asks for it.** If a plan would stack one object on another, the user must confirm it first.
3. **Never place objects near the table edge** (fall risk).
4. **Objects a little bigger** in the twin, so they are easier to grip.
5. **Realistic objects:** port the twin rendering from the teammate branch `origin/b/photo-to-twin` (by Justin Yoo): each object textured with its crop from the photo (GrabCut segmentation inside Gemma's box, oriented footprint and yaw, `crop_texture`), real sizes from Gemma's size estimates, and an inpainted photo of the desk as a mat under the objects. Read it with `git show origin/b/photo-to-twin:tidybot/real2sim.py` and `git show origin/b/photo-to-twin:tidybot/scene.py`; port the code, don't merge the branch (it uses the old desk.xml, floating gripper, and Gradio).
6. Root cause found for the failed run: **"Use sample desk" replaced the user's typed/spoken instruction with the fixture's saved one.**

### 9.2 Destinations (analysis -> plan -> spec)
- Gemma's `destination` for a target becomes either a container name (`"cup" | "bin" | "tray"`) or a placement object:
  `{"relation": "next_to" | "left_of" | "right_of" | "in_front_of" | "behind" | "on_top_of", "ref": <id of another object>}` or `{"relation": "region", "region": "left" | "right" | "front" | "back" | "center"}` (a desk area).
  "left/right/front/back" are as seen in the photo (left = image left = -x, front = image bottom = -y, back = image top = +y).
- Validation (review.py): an unknown relation, a missing or invalid `ref`, a `ref` equal to the object itself, or a `ref` that is itself moved -> fall back to the container default rule (cup for pens, bin for trash, tray otherwise) with a warning naming the object.
- **Stacking:** `on_top_of` is a stack. It needs explicit confirmation: the step gets `stack: true` and a decision control in Step 2 ("Stack it on the <ref>?" with **Place next to it** (default) and **Stack it**). Unconfirmed stacks become `next_to` the same ref. Step 3's recap says which items are stacked. Voice mode asks the question and accepts "stack" / "next to".
- **Spec step fields** (sim_spec.py), replacing the plain `place` string for table placements:
  `"place": "cup" | "bin" | "tray" | "table"`, and when `place == "table"`: `"target": {"relation", "ref_id", "ref_name", "region", "xy_hint": [x, y]}` (xy_hint = the plan-time resolved spot, for the preview and as a fallback) and `"allow_stack": bool` (true only for a confirmed on_top_of).
- Spec objects also carry `"box_px": [x0, y0, x1, y1]` and `"point_px": [x, y]` in `source_image` pixels (normalized), and `"size_m": [l, w, h]` when Gemma gave `size_cm`, so the sim can cut textures and size primitives. `source_image.path` must point at the stored photo.
- The prompt gains `"size_cm": [length, width, height]` per object (real size estimate). Keep the reply short: no new free-text fields.

### 9.3 Placement resolver (`tidybot/placement.py`, new, pure Python, owned by the sim agent)
`resolve(target, objects_now, mover, *, allow_stack=False) -> {"xy": [x, y], "z_on": float | None, "note": str}`
- `objects_now`: current footprints (sim gt at run time, or spec footprints at plan time); `mover`: the moved object's footprint size.
- `next_to` and the directional relations: the nearest spot beside the ref (in that direction; for next_to, the free side closest to the mover's current position) with a gap of about 1.5-2 cm, not overlapping any object or container, inside the reachable area, and at least `EDGE_MARGIN_M` (0.10 m) from every table edge. If the preferred side is blocked, try the other sides, then the nearest free spot; never fail outright.
- `region`: a free spot in that part of `scene.WORKSPACE` with the same constraints.
- `on_top_of` with `allow_stack`: the ref's xy, `z_on` = the ref's top. Without `allow_stack` it resolves like `next_to`.
- The plan-time call fills `xy_hint`; the run-time call (agent.py) uses live positions.

### 9.4 Sim and loop (sim agent)
- `Sim.place_at(xy, handling, z_on=None)`: set the object down on the table (or on a ref when stacking) at a gentle release height, then release; same handling rules as `place`.
- Tray and table placements never overlap other objects unless `allow_stack`: pick a free slot, or the free spot beside the tray. The bin may pile (that's what bins are for).
- run_episode: for `place == "table"`, resolve the target with live positions, place, then check. GemmaBrain.check gets a placement-aware prompt ("Is the Ruffles bag now next to the Fritos bag, not on top of anything?"); MockBrain checks geometry (gap below ~6 cm on the requested side, not stacked unless allowed).
- **Bigger objects:** raise the crowding floor so primitives are at least ~0.7x real size when possible, sized so every pickable object stays within the Panda's grasp; use more of the reachable area if needed (update `WORKSPACE` only if test_vision and the rest still pass).
- **Realistic textures** (`tidybot/textures.py`, new): from the spec's `source_image` + each object's `box_px`/`point_px`, GrabCut the object, crop its oriented texture (as in the branch), and put it on the object's top face (box primitives; bags, wrappers, phones, laptop, stickers). Add the inpainted desk mat over `WORKSPACE` (visual only). Cache textures in `outputs/<session_id>/tex/`. Must degrade gracefully (no photo or failed segmentation -> plain color, no crash). Look at the renders: the twin should read like the photo.

### 9.5 Web and logic (web agent)
- "Use sample desk" keeps the user's instruction: if the instruction box differs from the sample's saved instruction and Gemma is available (not mock), analyze the sample photo with real Gemma and that instruction; otherwise use the saved analysis and show a notice that the typed instruction was not used.
- Steps 2-4 show table destinations in words ("-> next to the Fritos bag", "-> left side of the desk", "-> on top of black phone (stack, needs your OK)"), the twin preview draws the resolved `xy_hint` with an arrow, and the risk/handoff tables include it.
- test_risk / test_web cover: relative destinations validated, stacking needs confirmation and defaults to next_to, a sample-desk analyze with a custom instruction in mock mode shows the notice.

### 9.6 Presets (quick demos, human request)
- Step 1 gets preset buttons that fill the instruction box and analyze right away, given the input photo:
  - **Clean up**: "Clean up my desk: trash in the bin, drinks on the tray, everything else lined up neatly where it is. Leave the laptop."
  - **Arrange by category**: "Arrange my desk by category: group objects of the same kind together, each group in its own area of the desk. Leave the laptop."
  - **Move to one side**: "Move everything to the left side of the desk. Leave the laptop." with a small side/corner picker (left, right, back, front, and the four corners).
- Voice: in voice mode, and from the mic button in Step 1, saying a preset name ("clean up", "arrange by category", "move everything to the left / to the back right corner") selects that preset. Free-form speech still works as before.
- Regions gain corners: `region` is `left | right | front | back | center | front_left | front_right | back_left | back_right` (as seen in the photo). placement.resolve packs several objects into one region without overlap, one after another with live positions.
- "Group together" uses the existing relations: the first object of a group goes to the group's region, the rest go `next_to` an earlier member of the same group. The prompt tells Gemma this; Python validates as usual.
- Presets never stack and keep the edge margin, like every other placement. High-risk items still default to Skip.
