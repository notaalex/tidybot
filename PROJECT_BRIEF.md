# Project brief: "TidyBot-Gemma" — real desk photo → digital twin → open-weight embodied reasoner tidies it

You are working on a hackathon project. Read this whole brief before writing code. Work milestone by milestone, run everything you write, and verify visually (save PNGs and look at them) before moving on.

**Session rule: this file is `PROJECT_BRIEF.md` (not auto-loaded; read it when a session starts). Read `STATUS.md` first (current state, next step, gotchas). Update it last, before ending any session — keep it under ~20 lines. Don't re-explore what STATUS.md already tells you.**

---

## 1. Who you're working with

- **I'm new to robotics simulation** — I've only done one MuJoCo onboarding task. When you report back, explain sim concepts briefly in plain language (e.g., what a freejoint, mocap body, or qpos is) the first time they come up.
- I prefer direct, concise communication. No filler.
- Our team has 3 people and ~6 hours at the hackathon. I have a Claude Max plan, so parallel agents are fine.

## 2. Hackathon context

Two prize tracks; the project must qualify for both:
- **DigitalOcean — Best Open-Source AI Project:** open-source or open-weight AI must be central. Agent skills, open-weight LLMs, or open-source model harnesses all count.
- **Best Use of Gemma 4:** Gemma 4 is Google DeepMind's open-weight (Apache 2.0) multimodal model family (sizes E2B, E4B, 26B MoE, 31B dense), accessed via the **Gemini API / Google AI Studio**. It supports image (and video) input, native function calling, structured JSON output, a thinking mode, and object pointing/detection.

The repo must be public and open source (MIT or Apache 2.0).

## 3. The idea (what we're building)

**Photo of a real messy desk → Gemma builds a digital twin in MuJoCo → a simulated robot tidies it from a natural-language request.** We have no physical robot arm at the hackathon, so the robot lives in simulation, but the scene comes from the real world.

Example request:

> "Clean up my desk: pens go in the cup, trash goes in the bin, leave the phone alone."

**Gemma 4 is the robot's "brain": it perceives the real photo, builds the scene, plans, and checks its own work. Plain Python does the geometry and motion.**

### Stage 1: Real-to-sim (photo → digital twin)
1. User uploads a **top-down phone photo** of a real desk.
2. User clicks the **4 desk corners** in the UI (reliable; Gemma corner detection is optional stretch).
3. Gemma identifies each object in the photo: name, category, dominant color, a size class, a center point, and for elongated objects (pens) two endpoints for orientation. Also any cup/bin/container it sees.
4. A **homography** (perspective transform, `cv2.getPerspectiveTransform` from the 4 clicked corners to the sim table rectangle) maps each pixel point to table coordinates.
5. Python spawns a matching primitive per object (pen → thin box, paper → sphere, can → cylinder, phone → flat box, unknown → small box) with Gemma's color, at the mapped pose. Overlaps are nudged apart; physics settles.
6. Show the photo and the twin side by side.

### Stage 2: Tidy the twin (the robot loop)
1. **Look:** Gemma gets an overhead camera image and returns JSON: each object's name, category, and a 2D pixel point on it.
2. **Plan:** Gemma turns the instruction + object list into ordered steps (`pick X → place in Y`), skipping objects it should leave alone.
3. **Act:** Python converts the pixel point to 3D (using the depth image) and runs scripted pick/place motions.
4. **Check (success detection):** Gemma compares before/after images and says whether the step succeeded. If not, re-point and retry (max 2 retries).
5. **Report:** summary of what moved where, retries, failures.

### Why this framing (use this in the README/writeup)

This mirrors **Google DeepMind's Gemini Robotics-ER** design: a reasoning model that handles perception, planning, and success detection, and *calls* lower-level controllers rather than moving motors directly. Gemini Robotics-ER 1.6 (April 2026) emphasizes pointing, counting, and success detection; Gemini Robotics 2 / ER 2 launched July 2026. ER is closed; **our project shows how far an open-weight model (Gemma 4) gets on the same job, with measured results.** DeepMind also released an open embodied-reasoning benchmark, **ERQA**, with the original Gemini Robotics report (arXiv 2503.20020) — a stretch goal is scoring Gemma 4 on a slice of it.

## 4. Non-negotiable design decisions

These were chosen deliberately to fit 6 hours. Don't change them without asking me.

1. **Orchestration is in Python; Gemma only returns decisions as JSON.** Do not let Gemma free-run native function calling for the core loop (more fragile, harder to debug). Native function calling is a stretch goal.
2. **Floating gripper, not a full arm.** The gripper is a MuJoCo **mocap body** (a kinematic body you move by setting `data.mocap_pos`; physics doesn't push it). This avoids inverse kinematics entirely. A full Franka arm (MuJoCo Menagerie + the `mink` IK library) is a stretch goal only.
3. **Kinematic grasp ("attach"), not physical grasping.** When the gripper "closes" within ~4 cm of an object, every sim step copy the gripper pose into that object's freejoint `qpos` and zero its `qvel`, until release. Gripper geoms have `contype="0" conaffinity="0"` (visual only). Fingers still animate open/close for the video.
4. **Failure injection:** `pick()` randomly "slips" (doesn't attach) with probability `slip_prob` (default 0.2). This is what makes success detection and retries matter.
5. **Simple primitive objects with distinct colors** (boxes, spheres, cylinders). The reasoning is the interesting part, not realistic meshes.
6. **Ground-truth scoring comes from the simulator**, never from Gemma's own judgment.
7. **A mock brain** that uses simulator ground truth (projected to pixels with a little noise) so the full pipeline runs with no API key. All Gemma calls sit behind one interface so mock and real are swappable.
8. **Scenes are built programmatically from an object list.** `assets/desk.xml` holds only the static parts (floor, table, lights, cameras, gripper). Objects (and cup/bin positions) are added in code from a list of dicts — use MuJoCo's `MjSpec` API or XML string templating. The same builder serves both random scenes (for eval) and photo-derived twins. Object list format:
   `{"name": "blue pen", "category": "pen", "shape": "pen", "rgba": [r,g,b,1], "xy": [x, y], "yaw": rad}`
9. **Twin fidelity is approximate on purpose.** Positions, colors, and categories should match the photo; exact shapes and sizes don't need to. Primitive sizes come from a fixed table per shape, not from the photo.

## 5. Environment notes

- Python 3.11+. `pip install mujoco numpy pillow gradio google-genai opencv-python`
- **Headless rendering:** on a Linux server without a display, `MUJOCO_GL=egl` may fail; **`MUJOCO_GL=osmesa` worked** (needs `libosmesa6`). On a Mac laptop, the default backend works; `python -m mujoco.viewer` opens an interactive viewer.
- Gemma API: use the `google-genai` SDK. API key (free from aistudio.google.com/apikey) in env var `GEMINI_API_KEY`. **Do not hardcode a model ID** — read it from env var `GEMMA_MODEL`. Gemma 4 IDs on the Gemini API: `gemma-4-26b-a4b-it` (MoE, faster; default) and `gemma-4-31b-it` (dense, strongest).
- Use `response_mime_type="application/json"` for structured output; `GemmaBrain._call_json` falls back to prompt-only JSON if the model rejects it.
- Thinking mode: `types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="minimal"|"high"))`. Use minimal for perceive/locate (latency), consider high for plan/check.
- **Run `scripts/gemma_hello.py` first:** it checks the key, JSON mode, and auto-detects Gemma's point coordinate format (sets the answer for `COORD_FORMAT`).
- Rate limits depend on the account tier (see AI Studio). On HTTP 429, back off and retry; keep eval runs small at first.

## 6. Repo layout

```
tidybot-gemma/
  README.md
  requirements.txt
  LICENSE                # Apache-2.0
  assets/desk.xml        # MuJoCo scene
  tidybot/
    sim.py               # scene loading, randomization, rendering, pick/place, ground truth (NO AI)
    vision.py            # pixel<->world conversion, drawing points on images
    scene.py             # build MuJoCo model from an object list (random or photo-derived)
    real2sim.py          # photo + 4 corners + Gemma objects -> homography -> object list
    brain.py             # Brain interface; GemmaBrain + MockBrain; all prompts live here
    agent.py             # perceive -> plan -> act -> check loop, logging
  scripts/
    test_sim.py          # milestone checks (scripted, no AI)
    run_agent.py         # one episode, saves frames + GIF + log
    eval.py              # N-seed benchmark, prints results table, writes CSV
  app.py                 # Gradio demo UI
  STATUS.md              # current state; read first, update last
  scripts/test_vision.py # DONE: camera-math checkpoint (markers + round trip)
  outputs/               # gitignored: images, gifs, logs
```

**Already done in the starter repo:** static `assets/desk.xml`; `vision.py` (tested); `real2sim.table_homography` / `map_points`; `brain.normalize_point` / `parse_json` / `GemmaBrain._call_json` + `perceive`. Everything else is a stub tagged with its milestone.

## 7. Technical spec

### 7.1 Scene (`assets/desk.xml`)
- Units are meters. z is up.
- Floor plane + skybox/checker texture + 2 lights.
- **Table:** box, top surface at z = 0.40, roughly 1.2 m (x) × 0.8 m (y).
- **Cup (pen holder):** static open box made of a floor + 4 thin walls; inner half-width ~0.065 m (must fit a 10 cm pen lying flat), wall height 0.12 m. Place around (0.38, 0.22).
- **Bin:** static open box; inner half-width ~0.09 m, wall height 0.08 m. Place around (0.38, −0.18).
- **Objects** (added by `scene.py`, each its own body with `<freejoint/>`). The default random-scene set, which also defines the shape table, with distinct colors:
  - 3 pens: thin boxes, ~10 cm × 1.4 cm × 1.4 cm (boxes so they don't roll). Colors: blue, red, black. Category `pen`.
  - 2 crumpled paper balls: spheres r≈2.5 cm, white/cream, `condim="6"` with rolling friction so they don't roll away. Category `trash`.
  - 1 empty soda can: short cylinder. Category `trash`.
  - 1 phone: flat dark box ~8 × 15 × 1 cm. Category `keep`.
- **Gripper:** mocap body named `gripper`; body origin = fingertip point. Visual palm box, two finger child bodies (`finger_l`, `finger_r`) whose x-offset you change via `model.body_pos` to open/close, and a vertical cylinder rising ~0.8 m (looks like a gantry arm). All gripper geoms `contype="0" conaffinity="0"`. Park pose out of the overhead view (e.g., (0, 0.6, 0.8)).
- **Cameras:**
  - `overhead`: straight down from ~(0, 0, 1.6), default orientation (image right = +x, image up = +y), `fovy="45"`. Must see the whole table.
  - `front`: angled demo view, e.g. `pos="0 -1.2 1.1" xyaxes="1 0 0 0 0.5 0.866"`.

### 7.1b `scene.py` and `real2sim.py`
- `build_model(objects, cup_xy=None, bin_xy=None) -> (model, data)`: loads the static `desk.xml`, adds a freejoint body per object using a fixed shape table (pen, paper, can, phone, box), places cup and bin (defaults from 7.1 if not in the photo), returns a ready model.
- `random_objects(seed)`: the eval scene generator (positions x∈[−0.5, 0.2], y∈[−0.3, 0.3], min spacing ~9 cm, random pen yaw).
- `real2sim.photo_to_objects(photo, corners_px, brain, table_dims=(1.2, 0.8))`:
  - `brain.perceive_photo(photo)` → objects with `name, category, shape, color_hex, point:[x,y]`, plus `endpoints:[[x1,y1],[x2,y2]]` for pens, plus any `cup`/`bin`.
  - Homography from the 4 clicked corners (order: top-left, top-right, bottom-right, bottom-left) to the sim table rectangle in world xy.
  - Map points; yaw from mapped endpoints; clamp to the table with a 3 cm margin; push apart objects closer than ~6 cm; drop objects that land inside the cup/bin footprint.
  - Return the object list + a debug image (photo with points, corners, and labels drawn).
- Checkpoint test: a synthetic "photo" (render the overhead camera of a random scene, optionally warp it with a perspective transform to simulate a tilted phone) run through `photo_to_objects` with MockBrain must recover each object's xy within ~3 cm.

### 7.2 `sim.py`
- `Sim(objects, slip_prob=0.2)` built via `scene.build_model`; settles physics ~200 steps after creation.
- `render(camera="overhead", w=640, h=480) -> rgb`, `render_depth(...) -> depth (meters)`. Use `mujoco.Renderer`; `enable_depth_rendering()` for depth.
- `move_to(xyz, steps)`: interpolate `mocap_pos` smoothly, stepping physics each frame and updating any attached object.
- `pick(xyz) -> bool`: hover above → descend → close fingers → attach nearest object within 4 cm (unless slip) → lift. Returns whether something was attached (the agent must NOT use this return value for success decisions — that's Gemma's job; it's for logs only).
- `place(container)`: move above container center, lower to just above wall top, detach, open, lift, return to park, settle.
- `gt_objects()`: name, category, world position.
- `gt_in_container(name, container)`: inside the container's inner bounds and below wall top.
- `gt_score(goal)`: per-object correctness; `keep` objects must not move > 2 cm.
- Optional frame recording from the `front` camera for GIFs.

### 7.3 `vision.py` — pixel → 3D
MuJoCo cameras look down their local −z axis, x right, y up.
```python
def pixel_to_world(u, v, depth, model, data, cam="overhead", W=640, H=480):
    cid = model.camera(cam).id
    f = (H / 2) / np.tan(np.deg2rad(model.cam_fovy[cid]) / 2)
    z = depth[v, u]
    p_cam = np.array([(u - W/2) * z / f, -(v - H/2) * z / f, -z])
    return data.cam_xpos[cid] + data.cam_xmat[cid].reshape(3, 3) @ p_cam
```
Also write the inverse `world_to_pixel` (needed by MockBrain and for tests) and `draw_points(img, points, labels)`.

### 7.4 `brain.py`
Interface:
```python
class Brain:
    def perceive_photo(self, photo) -> dict                 # real photo: {"objects": [...], "cup": {...}|None, "bin": {...}|None}
    def perceive(self, image, instruction) -> list[dict]   # sim render: [{name, category, point:[x,y], reason}]
    def plan(self, objects, instruction) -> list[dict]     # [{"pick": name, "place": "cup"|"bin"}]
    def locate(self, image, name) -> [x, y] | None          # re-point a single object before each attempt
    def check(self, before, after, step) -> dict            # {"success": bool, "reason": str}
```
- `GemmaBrain`: images sent as PIL images with the prompt; JSON output; robust parsing (strip code fences, retry once on invalid JSON).
- `MockBrain(sim)`: answers from ground truth (projected points + ~3 px noise; `check` uses `gt_in_container`).
- **Coordinate format is the #1 likely bug.** Prompt for pixel `[x, y]` with origin top-left on a 640×480 image, but Google models often return `[y, x]` or values normalized to 0–1000. Write one `normalize_point()` function with a config switch, and a script that draws Gemma's points on 5 test images so a human can verify.
- Perception prompt (starting point):
  ```
  You see an overhead image of a desk (640x480 pixels, origin top-left).
  Instruction: "{instruction}"
  Return JSON: a list of objects on the desk (not the cup or bin), each with
    "name" (short, include color), "category" ("pen" | "trash" | "keep"),
    "point": [x, y] pixel at the object's center, "reason": short.
  ```
- Check prompt: give before and after images + the step; ask whether the named object is now inside the target container. JSON `{success, reason}`.

### 7.5 `agent.py`
```python
objs  = brain.perceive(img, instruction)
steps = brain.plan(objs, instruction)
for step in steps:
    for attempt in range(3):
        before = sim.render()
        pt = brain.locate(before, step["pick"])          # re-point every attempt; objects move
        sim.pick(pixel_to_world(*pt, sim.render_depth(), ...))
        sim.place(step["place"])
        res = brain.check(before, sim.render(), step) if use_check else {"success": True}
        log(...)
        if res["success"]: break
```
Return a structured log (steps, points, attempts, Gemma reasons, timings) for the UI and eval.

### 7.6 `eval.py`
Run N seeds (default 20) × instruction types:
- Plain: "pens in the cup, trash in the bin"
- Exclusion: "...but leave the phone alone"
- World knowledge: "throw out anything that looks used; put writing tools away"

Report, with self-check ON vs OFF:
| Metric |
|---|
| Task success (every object correct) |
| Objects placed correctly (%) |
| Wrong-object moves (e.g., moved the phone) |
| Gemma check agrees with ground truth (%) — measures success-detection accuracy |
| Avg retries, avg Gemma calls, wall time per episode |

Write a CSV and print a markdown table. Optional: same eval with Gemini Robotics-ER 1.6 via the Gemini API as a comparison column (keep the brain interface model-agnostic).

### 7.7 `app.py` (Gradio)
Two tabs:
- **Real desk (main demo):** upload a photo → click 4 desk corners on the image → "Build twin" shows photo (with Gemma's labeled points) next to the sim overhead render → instruction textbox → "Tidy" runs the loop.
- **Random desk:** seed + slip-probability slider, for quick testing and eval.

Outputs in both: overhead image with Gemma's points drawn, live reasoning log, step checklist, and a GIF/video from the front camera.

## 8. Milestones (do them in order; each has a checkpoint)

| # | Milestone | Checkpoint (must pass before moving on) |
|---|---|---|
| M1 | Scene builder + rendering | `scene.build_model` works from an object list; PNGs of overhead and front views for 3 random seeds look correct; whole table visible overhead; gripper out of view |
| M2 | Scripted motion | Using ground-truth positions (no AI), a script moves every pen to the cup and trash to the bin; `gt_score` = 100% with `slip_prob=0` |
| M3 | Pixel ↔ 3D | Round-trip test: `world_to_pixel` then `pixel_to_world` within 1–2 cm for every object |
| M4 | MockBrain + agent loop | Full episode clears the desk with `slip_prob=0.2`, visible retries in the log, GIF saved |
| M5 | GemmaBrain | Gemma's points drawn on 5 images land on objects; coordinate format confirmed and normalized |
| M6 | Real end-to-end (random scene) | One full episode with Gemma succeeds; save GIF + log |
| M7 | Real-to-sim | Synthetic-photo test recovers object xy within ~3 cm (MockBrain); then 3 real phone photos produce sensible twins (side-by-side images saved) and the robot tidies one |
| M8 | Eval | 20-seed table with check ON vs OFF (Mock first to validate the harness, then Gemma) |
| M9 | UI + README | Gradio app works with both tabs; README has architecture diagram, photo→twin example, results table, DeepMind ER framing, how to run |

**Building M7 early:** `scene.py` (object-list builder) is part of M1, so real-to-sim only adds `real2sim.py` + `perceive_photo`. Person B can prototype `perceive_photo` on real desk photos from minute one; it doesn't depend on the robot.

**Photo tips for the team:** shoot straight down, whole desk in frame, good light, objects not stacked, 4 desk corners visible (or tape 4 markers to define the rectangle).

Stretch (only after M9): full Franka arm via Menagerie + `mink`; native function calling; ERQA subset score; local Gemma inference (e.g., via Ollama/vLLM) for the open-source angle; gauge-reading "agentic vision" mini-task.

## 9. How to work (for you, Claude Code, and any subagents)

- **Run what you write.** After each milestone, run its checkpoint script, save images to `outputs/`, and *look at them*. Report pass/fail with numbers.
- **One milestone at a time** on the critical path (M1→M4). Parallelizable once M2 passes:
  - Agent A: `sim.py` / `vision.py` (M1–M3)
  - Agent B: `brain.py` prompts + coordinate verification (M5) — can start immediately with saved overhead PNGs
  - Agent C: `agent.py`, `eval.py`, `app.py` against MockBrain (M4, M7, M8)
- **Keep it simple.** If physics misbehaves (objects bouncing out, jitter), prefer simplifying (bigger containers, lower release height, more settle steps, higher friction) over clever fixes.
- **Time-boxing:** if M2 isn't working after ~1.5 hours of hackathon time, cut to fewer objects / bigger containers / "teleport" motion. If the loop is flaky at 3.5 h, hardcode plan order and keep perceive + check. If short on time at 4.5 h, run 5 seeds instead of 20.
- Never commit API keys. `.env` + `.gitignore`.
- When you finish a milestone, give me: what works, the checkpoint result, one image path, and what's next — in a few lines.

## 10. Demo plan (what we're building toward)

90-second video:
1. Snap a photo of a real messy desk at the venue; click the corners; the digital twin appears next to it.
2. Type the instruction; Gemma's points appear on the overhead render.
3. Robot clears the desk; one grasp slips; Gemma's check catches it ("the pen is still on the desk") and it retries.
4. Results table: success with vs. without self-check, and Gemma's check accuracy.
5. Close: "Open-weight embodied reasoning in the style of Gemini Robotics-ER. Next: a real arm and our Triton Droids humanoid."

**Start by reading STATUS.md, then do the next milestone it lists.**
