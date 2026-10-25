# Status

Keep this under ~20 lines. Every agent session: read this first, update it last.

## Done
- Static scene `assets/desk.xml` (table, lights, overhead + front cameras, floating gripper parked out of view).
- `tidybot/vision.py`: `pixel_to_world`, `world_to_pixel`, `draw_points`. Checked by `scripts/test_vision.py`:
  markers land within 1 px; pixel→3D round trip max 0.3 cm.
- `real2sim.table_homography` / `map_points` implemented; `brain.normalize_point` / `parse_json` implemented.
- `scripts/gemma_hello.py`: first Gemma call; checks key + JSON mode, detects coordinate format (needs a key to run).
- Conda env `tidybot` (`environment.yml`: Python 3.11, MuJoCo 3.3.4, same base as the onboarding `mujoco_cpu` env); `test_vision.py` passes in it.
- `assets/droids/`: onboarding `DropCubeInBinEnv.xml` (Panda, wood table at z = 0.76, bin, cube) copied as-is; loads and renders. Not wired into `tidybot/` yet.
- Everything else is stubbed with TODOs tagged by milestone.

## Next
- Person B: put key in `.env`, run `scripts/gemma_hello.py`, set `COORD_FORMAT`, note the result here.
- M1: `scene.random_objects` + `scene.build_model` (cup, bin, objects), `Sim.__init__` / `render` / `render_depth`.

## Gotchas
- Overhead camera: image right = +x, image up = +y, origin top-left. Table spans x ±0.6, y ±0.4, top at z = 0.40.
- Headless Linux needs `MUJOCO_GL=osmesa` (EGL failed). Mac: default works, but warns "ARB_clip_control unavailable ... depth accuracy will be limited"; RGB is fine, check precision when M1 adds `render_depth`.
- Geoms don't accept a `specular` attribute (materials do).
- Load `assets/droids/DropCubeInBinEnv.xml` by absolute path: a relative path doubles its included texture paths and fails.
