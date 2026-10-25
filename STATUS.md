# Status

Keep this under ~20 lines. Every agent session: read this first, update it last.

## Done
- Static scene `assets/desk.xml` (table, lights, overhead + front cameras, floating gripper parked out of view).
- `tidybot/vision.py`: `pixel_to_world`, `world_to_pixel`, `draw_points`. Checked by `scripts/test_vision.py`:
  markers land within 1 px; pixel→3D round trip max 0.3 cm.
- `real2sim.table_homography` / `map_points` implemented; `brain.normalize_point` / `parse_json` implemented.
- `scripts/gemma_hello.py`: first Gemma call; checks key + JSON mode, detects coordinate format (needs a key to run).
- Everything else is stubbed with TODOs tagged by milestone.

## Next
- Person B: put key in `.env`, run `scripts/gemma_hello.py`, set `COORD_FORMAT`, note the result here.
- M1: `scene.random_objects` + `scene.build_model` (cup, bin, objects), `Sim.__init__` / `render` / `render_depth`.

## Gotchas
- Overhead camera: image right = +x, image up = +y, origin top-left. Table spans x ±0.6, y ±0.4, top at z = 0.40.
- Headless Linux needs `MUJOCO_GL=osmesa` (EGL failed). Mac: default works.
- Geoms don't accept a `specular` attribute (materials do).
