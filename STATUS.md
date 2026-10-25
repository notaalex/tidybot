# Status

Keep this under ~20 lines. Every agent session: read this first, update it last.

## Done
- End-to-end demo (branch `feat/e2e-demo`, contract `prompts/e2e-contract.md`): photo + voice -> Gemma risk review -> confirm -> sim spec -> Panda twin run with live view, step log, report, GIF.
- Sample is the real photo `fixtures/photos/desk_screenshot.png`: 16 objects, uncapped bottle High (open liquid), phones High.
- Rubric: electronic targets are High (skip by default, "Move it carefully" allowed); only hot targets are Never.
- Mock run of the sample plan: 8/8 moved, 2 retries, about 80 s. Checks: test_vision, test_risk, test_web, test_sim, test_run.

## Next
- Human tests: webcam, mic and voice mode, a portrait phone photo, phone over LAN, a full real-Gemma run.
- Reckless handling spills 0/20 balls, so careful vs reckless shows no difference yet (spill tuning in `sim.py`).
- Set-of-marks locate picks 6/8 right on the twin; misses are look-alike primitives (bottle vs glass, tiny cap). Make shapes more distinct.
- Confirm live Gemma returns `open` for the bottle (the fixture value was hand-added).
- Merge `droids-scene` and `feat/e2e-demo` into `main`.

## Gotchas
- Gemma 4 points: analyze uses `xy_1000` (`COORD_FORMAT`); locate on sim renders uses `yx_1000` (`LOCATE_COORD_FORMAT`) because Gemma swapped axes there. Always normalize with the real image size.
- `gemma-4-31b-it` often returns 503; calls fall back to `GEMMA_MODEL`. Call `load_dotenv()` before importing `tidybot.brain`.
- Sim frame: droids table top z = 0.76; the photo desk maps onto `scene.WORKSPACE` (the Panda's top-down reach). Import constants from `scene.py`.
- Load droids XMLs by absolute path (relative paths double included texture paths). The Mac `ARB_clip_control` warning is harmless.
- `uvicorn --reload` wipes in-memory sessions ("Session expired").
