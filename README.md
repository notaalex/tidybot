# TidyBot-Gemma

**Real desk photo → digital twin in MuJoCo → an open-weight embodied reasoner (Gemma 4) tidies it from a natural-language request.**

Gemma 4 is the robot's brain: it perceives the photo, builds the scene, plans, and checks its own work (success detection). Plain Python does the geometry and motion. The design mirrors Google DeepMind's Gemini Robotics-ER, a reasoning model that calls lower-level controllers, using an open model instead.

> Work in progress (hackathon build). See `PROJECT_BRIEF.md` for the full spec and `STATUS.md` for current state.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY and GEMMA_MODEL
python scripts/test_vision.py   # should print PASS and write images to outputs/
```

Headless Linux: prefix commands with `MUJOCO_GL=osmesa` (needs `libosmesa6`). Interactive viewer on a laptop: `python -m mujoco.viewer --mjcf assets/desk.xml`.

## Layout

| Path | What |
|---|---|
| `assets/desk.xml` | Static scene: table, lights, cameras, floating gripper |
| `tidybot/scene.py` | Builds a MuJoCo model from an object list (random or from a photo) |
| `tidybot/sim.py` | Rendering, scripted pick/place, ground truth (no AI) |
| `tidybot/vision.py` | Pixel ↔ 3D conversion |
| `tidybot/real2sim.py` | Photo + 4 corners → object list via homography |
| `tidybot/brain.py` | Gemma 4 calls and prompts; MockBrain for offline runs |
| `tidybot/agent.py` | perceive → plan → act → check loop |
| `scripts/` | Checkpoints, single episode, evaluation |
| `app.py` | Gradio demo |

## Team workflow

- Each person owns their files (see PROJECT_BRIEF.md §9). Short branches, merge to `main` every 30–60 min; `main` must always run.
- Agents: read `STATUS.md` first, update it at the end of every session.
- Never commit `.env`. 

## License

Apache-2.0
