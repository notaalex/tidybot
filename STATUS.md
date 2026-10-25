# Status

Keep this under ~20 lines. Every agent session: read this first, update it last.

## Done
- End-to-end demo (contract `prompts/e2e-contract.md`, sections 1-9): photo + voice -> Gemma risk review -> confirm -> sim spec -> Panda twin run with live view, step log, report, GIF.
- Round 2: free-form destinations (next to / left of / ... / desk areas and corners), stacking only after "Stack it?" confirmation, edge margin, presets (Clean up, Arrange by category, Move to one side) by button or voice, sample desk keeps the user's instruction, photo-textured objects + inpainted desk mat (ported from `b/photo-to-twin` by Justin Yoo).
- Rubric: open liquid and electronics are High (overridable); only hot targets are Never.
- Checks pass: test_vision, test_risk, test_web, test_sim, test_run.

## Next
- **Real-size twin (decided):** Justin's scene exactly (desk.xml table, real-scale objects, desk mat) with the Panda on a linear rail along the table so it reaches the whole desk. Fixes the cramped, thin objects and "next to" failing on the full sample desk.
- Presets: "Arrange by category" falls back to the tray (Gemma makes reference loops); "Move to one side" lands outside a crowded corner.
- Human tests: webcam, mic and voice mode, phone over LAN. Reckless spills 0/20 (no tuning yet).

## Gotchas
- Gemma 4 points: analyze uses `xy_1000` (`COORD_FORMAT`); locate on sim renders uses `yx_1000` (`LOCATE_COORD_FORMAT`). Always normalize with the real image size.
- `gemma-4-31b-it` often returns 503; calls fall back to `GEMMA_MODEL`. Analysis takes ~30-50 s (Gemma outputs ~45 tokens/s). Call `load_dotenv()` before importing `tidybot.brain`.
- Load droids XMLs by absolute path. The Mac `ARB_clip_control` warning is harmless. `uvicorn --reload` wipes in-memory sessions.
