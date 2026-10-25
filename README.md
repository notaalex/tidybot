# TidyBot-Gemma

**Photo of a real desk + a spoken instruction -> Gemma 4 risk review -> you confirm -> a Panda arm tidies the MuJoCo digital twin while you watch.**

Built for people who find a messy desk hard to deal with, including people with motor or visual disabilities: voice input, read-aloud prompts, and spoken answers work throughout.
Gemma 4 is the robot's brain: it identifies every object and how to handle it, finds each object in the sim, and checks its own work.
A Python rubric, never Gemma, decides risk, and plain Python does the geometry and motion.
The design mirrors Google DeepMind's Gemini Robotics-ER, a reasoning model that calls lower-level controllers, using an open model instead.

> Hackathon build. `STATUS.md` has the current state; `prompts/e2e-contract.md` is the build contract.

## Run the demo

Conda env on the same base as the Triton Droids onboarding env (`mujoco_cpu`): conda-forge, Python 3.11, MuJoCo 3.3.4.

```bash
conda env create -f environment.yml && conda activate tidybot
cp .env.example .env        # add GEMINI_API_KEY; leave it empty (or MOCK=1) for the offline sample desk
uvicorn server.main:app     # then open http://localhost:8000 in Chrome
```

Add `--reload` while editing code; a reload wipes in-progress sessions.
Phone on the same Wi-Fi: start with `--host 0.0.0.0` and open `http://<laptop-ip>:8000` (the photo input works; the mic needs Chrome on localhost or HTTPS).

After `requirements.txt` gains packages: `conda env update -f environment.yml`.
After it drops packages, recreate the env: `conda env remove -n tidybot`, then `conda env create -f environment.yml`.

## How it works

1. **Photo and instruction:** upload a photo or use the webcam; type or speak the instruction.
2. **Risk review:** Gemma 4 returns every object with its attributes, handling, and the desk corners (JSON). Python maps them onto the robot's reachable workspace and rates each one Low, Medium, High, or Never. High items are skipped unless you choose "Move it carefully".
3. **Confirm:** a plain recap of what moves and what stays, read aloud in voice mode.
4. **Sim handoff:** the final risk table, a plan preview, and `sim_spec.json` + `sim_handoff.md`.
5. **Run in sim:** the spec builds the twin in the onboarding scene (Panda on a wood table). For each step Gemma picks the object from numbered marks on the overhead render, the Panda picks and places it with its handling profile, and Gemma checks the result (up to 2 retries). Live video, a step log, then a report and a GIF.

## Checks

```bash
python scripts/test_vision.py   # camera math
python scripts/test_risk.py     # rubric, validation, plan logic
python scripts/test_web.py      # API in mock mode
python scripts/test_sim.py      # twin, handling, robot loop with MockBrain (about 1 min)
python scripts/test_run.py      # Step 5 endpoints end to end in mock mode
python scripts/gemma_hello.py   # Gemma key, JSON mode, point format
python scripts/run_agent.py --spec fixtures/sim_spec_example.json --mock   # one episode -> outputs/
```

Viewers: `python -m mujoco.viewer --mjcf "$PWD/assets/droids/tidybot_scene.xml"` (the twin's base scene) or `"$PWD/assets/droids/DropCubeInBinEnv.xml"` (the original onboarding scene).
Droids scenes need the absolute path; a relative one breaks their texture paths.
Headless Linux: prefix commands with `MUJOCO_GL=osmesa` (needs `libosmesa6`).

## Layout

| Path | What |
|---|---|
| `server/main.py`, `server/run_routes.py` | FastAPI app: analyze, plan, approve, files; run, SSE events, MJPEG stream, report |
| `web/` | The page: `index.html`, `app.js` (steps 1-4, voice), `run.js` (step 5), CSS |
| `tidybot/brain.py` | Gemma 4 calls and prompts (analyze, locate with marks, check) with model fallback; MockBrain for offline runs |
| `tidybot/risk.py` | Risk rubric and handling profiles (pure functions) |
| `tidybot/review.py` | Gemma output -> validated objects mapped to the workspace, risk, decisions -> ordered plan |
| `tidybot/sim_spec.py` | Plan -> `sim_spec.json` and `sim_handoff.md` |
| `tidybot/session.py` | In-memory sessions; artifacts in `outputs/<session_id>/` |
| `tidybot/scene.py` | Sim frame constants and the twin builder (spec -> MuJoCo model) |
| `tidybot/arm.py` | Panda IK and trajectories (ported from the onboarding planner) |
| `tidybot/sim.py` | Rendering, pick and place with handling, weld grasp, spill and break metrics (no AI) |
| `tidybot/agent.py` | Robot loop: locate -> pick -> place -> check, with retries |
| `tidybot/runner.py` | Background run per session: frames, events, GIF, report |
| `tidybot/real2sim.py`, `tidybot/vision.py` | Photo -> workspace homography; pixel <-> 3D |
| `assets/droids/` | Triton Droids onboarding scene (copied as-is) + `tidybot_scene.xml` |
| `assets/desk.xml` | Legacy floating-gripper scene (camera-math test) |
| `fixtures/` | Sample desk photo, its saved Gemma analysis, an example sim spec |
| `prompts/` | Build briefs: `web-demo.md`, `e2e-contract.md` |
| `scripts/` | Checks, one episode, Gemma hello |

## Team workflow

- Short branches, merge to `main` often; `main` must always run.
- Agents: read `STATUS.md` first, update it at the end of every session.
- Never commit `.env`.

## License

Apache-2.0
