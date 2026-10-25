"""Checkpoint for Step 5 (run in sim) through the real web app, in mock mode (no API key needed).

1. Analyze the sample desk, approve the defaults (the spec has steps), then approve again moving only the
   first item (keeps the run short; the full-plan run is the same code path).
2. POST /api/run -> 200; a second POST while it runs -> 409; bad requests -> readable 400 / 404.
3. SSE /api/events: step events arrive live (before done), in order, ending with done; replay works after.
4. The report has every contract field; outputs/<id>/run.gif and report.json exist; /api/report and
   /stream (MJPEG, ends after the run with the final frame) work.

Usage:  python scripts/test_run.py
"""
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

os.environ["MOCK"] = "1"          # MockBrain: ground-truth locate/check, no Gemma calls
os.environ["SIM_REALTIME"] = "0"  # run the sim as fast as it goes
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402
from starlette.routing import NoMatchFound  # noqa: E402

from server import main  # noqa: E402
from server.run_routes import build_run_router  # noqa: E402
from tidybot.session import SESSION_EXPIRED  # noqa: E402

TIMEOUT_S = 300
REPORT_KEYS = ("moved", "skipped", "left", "spilled_balls", "total_balls", "broken", "retries", "steps",
               "gemma_calls", "wall_time_s")
ok = True


def check(cond, msg):
    global ok
    print(("  ok   " if cond else "  FAIL ") + msg)
    ok &= bool(cond)
    return cond


def watchdog():
    print(f"FAIL - the run didn't finish within {TIMEOUT_S} s")
    sys.stdout.flush()
    os._exit(1)


def make_app():
    """The real app; if main.py doesn't include the run routes yet, put them in front of it."""
    try:
        main.app.url_path_for("start_run")  # resolves through included routers too
        return main.app, "main.py"
    except NoMatchFound:
        pass
    app = FastAPI()
    app.include_router(build_run_router(get_session=main.lookup, is_mock=lambda: main.mock_reason() is not None))
    app.mount("/", main.app)
    return app, "test app (run router + main.app)"


def sse_events(lines):
    """Iterate SSE lines -> (arrival time, event dict) for each data message."""
    for line in lines:
        if line.startswith("data: "):
            yield time.monotonic(), json.loads(line[6:])


def main_test():
    timer = threading.Timer(TIMEOUT_S, watchdog)
    timer.daemon = True
    timer.start()
    app, where = make_app()
    print(f"routes from: {where}")
    with TestClient(app) as c:
        # ---- 1. analyze + approve
        r = c.post("/api/analyze", data={"sample": "true"})
        check(r.status_code == 200, f"analyze sample -> {r.status_code}")
        a = r.json()
        sid = a["session_id"]

        r = c.post("/api/run", json={"session_id": sid})
        check(r.status_code == 400 and "Confirm the plan" in r.json()["detail"],
              f"run before approve -> {r.status_code} {r.json().get('detail')!r}")

        r = c.post("/api/approve", json={"session_id": sid, "choices": {}})
        check(r.status_code == 200, f"approve defaults -> {r.status_code}")
        plan = r.json()["plan"]
        n_default = len(r.json()["sim_spec"]["steps"])
        check(n_default >= 1, f"default plan moves {n_default} items")

        keep = plan["move"][0]
        choices = {}
        for m in plan["move"][1:]:
            o = next(o for o in a["objects"] if o["id"] == m["object_id"])
            if "skip" in o["allowed_decisions"]:
                choices[str(o["id"])] = "skip"
        r = c.post("/api/approve", json={"session_id": sid, "choices": choices})
        spec = r.json()["sim_spec"]
        check(r.status_code == 200 and len(spec["steps"]) >= 1,
              f"approve short plan -> {len(spec['steps'])} step(s): {[s['pick'] for s in spec['steps']]}")
        folder = ROOT / "outputs" / sid

        # ---- 2. start, 409 while running, 404s
        t0 = time.monotonic()
        r = c.post("/api/run", json={"session_id": sid})
        check(r.status_code == 200 and r.json().get("ok") is True and r.json().get("mode") == "mock",
              f"POST /api/run -> {r.status_code} {r.json()}")
        r2 = c.post("/api/run", json={"session_id": sid})
        check(r2.status_code == 409, f"second POST while running -> {r2.status_code} {r2.json().get('detail')!r}")
        r = c.get(f"/api/run/{sid}")
        check(r.json().get("status") == "running", f"GET /api/run status -> {r.json().get('status')}")
        r = c.get(f"/api/report/{sid}")
        check(r.status_code == 404, f"report before the end -> {r.status_code}")
        for path in ("/api/events/ffffffffffff", "/stream/ffffffffffff", "/api/report/ffffffffffff"):
            r = c.get(path)
            check(r.status_code == 404 and r.json()["detail"] == SESSION_EXPIRED, f"unknown session {path} -> 404")
        r = c.post("/api/run", json={"session_id": "nope"})
        check(r.status_code == 404 and r.json()["detail"] == SESSION_EXPIRED, "POST /api/run unknown session -> 404")

        # ---- 3. live SSE until done
        events = []
        with c.stream("GET", f"/api/events/{sid}") as s:
            check(s.headers["content-type"].startswith("text/event-stream"), f"SSE content-type {s.headers['content-type']}")
            for t, e in sse_events(s.iter_lines()):
                events.append((t - t0, e))
                if e["type"] in ("done", "error"):
                    break
        wall = time.monotonic() - t0
        types = [e["type"] for _, e in events]
        steps = [e for _, e in events if e["type"] == "step"]
        print(f"  run took {wall:.1f} s, {len(events)} events: "
              + ", ".join(f"{e['order']}:{e['status']}" for e in steps))
        check(types[-1] == "done", f"stream ends with done (got {types[-1]!r}"
              f"{': ' + events[-1][1].get('text', '') if types[-1] == 'error' else ''})")
        check(steps and steps[0]["status"] == "running" and steps[-1]["status"] in ("ok", "failed"),
              "step events: running first, ok/failed last")
        check(all(set(e) >= {"order", "object_id", "text", "status", "reason", "attempt"} for e in steps),
              "every step event has order, object_id, text, status, reason, attempt")
        first_step_t = next(t for t, e in events if e["type"] == "step")
        check(events[-1][0] - first_step_t > 1.0,
              f"events stream live (first step at {first_step_t:.1f} s, done at {events[-1][0]:.1f} s)")
        n_retry = sum(e["status"] == "retry" for e in steps)

        report = events[-1][1].get("report", {})
        missing = [k for k in REPORT_KEYS if k not in report]
        check(not missing, f"report has every contract field (missing: {missing})")
        check(len(report.get("moved", [])) + len(report.get("failed", [])) == len(spec["steps"]),
              f"report: moved {report.get('moved')} failed {report.get('failed', [])}")
        check(report.get("retries") == n_retry, f"report retries {report.get('retries')} == retry events {n_retry}")
        print(f"  report: spilled {report.get('spilled_balls')}/{report.get('total_balls')}, broken "
              f"{report.get('broken')}, gemma_calls {report.get('gemma_calls')}, skipped {len(report.get('skipped', []))}, "
              f"left {len(report.get('left', []))}, wall {report.get('wall_time_s')} s")

        # ---- 4. files, report endpoint, replay, MJPEG
        gif, rep = folder / "run.gif", folder / "report.json"
        check(gif.is_file() and rep.is_file(), f"{gif.relative_to(ROOT)} and report.json exist")
        if gif.is_file():
            with Image.open(gif) as im:
                n_frames = im.n_frames
                check(2 <= n_frames <= 201 and im.size == (480, 360),
                      f"run.gif: {n_frames} frames, {im.size}, {gif.stat().st_size // 1024} KB")
        if rep.is_file():
            check(json.loads(rep.read_text())["run_id"] == report["run_id"], "report.json is this run's report")
        r = c.get(f"/api/report/{sid}")
        check(r.status_code == 200 and r.json()["run_id"] == report["run_id"], f"GET /api/report -> {r.status_code}")
        r = c.get(f"/api/run/{sid}")
        check(r.json().get("status") == "done", f"GET /api/run status after -> {r.json().get('status')}")

        with c.stream("GET", f"/api/events/{sid}") as s:
            replay = [e for _, e in sse_events(s.iter_lines())]
        check([e["type"] for e in replay] == types, f"SSE replay after the end: {len(replay)} events, same order")

        with c.stream("GET", f"/stream/{sid}") as s:
            ctype = s.headers["content-type"]
            body = b"".join(s.iter_bytes())
        n_parts = body.count(b"--frame\r\n")
        check(ctype.startswith("multipart/x-mixed-replace") and n_parts >= 1 and b"\xff\xd8" in body,
              f"MJPEG after the end: {ctype}, {n_parts} part(s), {len(body) // 1024} KB, then closed")

        keep_dir = ROOT / "outputs" / "test_run"
        keep_dir.mkdir(exist_ok=True)
        for name in ("run.gif", "report.json"):
            if (folder / name).is_file():
                shutil.copyfile(folder / name, keep_dir / name)

        # A new run after the first finished (an empty plan, so it's quick: build the twin, report, done).
        o_keep = next(o for o in a["objects"] if o["id"] == keep["object_id"])
        if "skip" in o_keep["allowed_decisions"]:
            choices[str(o_keep["id"])] = "skip"
        c.post("/api/approve", json={"session_id": sid, "choices": choices})
        r = c.post("/api/run", json={"session_id": sid})
        check(r.status_code == 200, f"a new run after the first finished -> {r.status_code}")
        with c.stream("GET", f"/api/events/{sid}") as s:  # let it finish so no thread outlives the test
            last = [e for _, e in sse_events(s.iter_lines())][-1]
        check(last["type"] == "done", "second run finished too")
    timer.cancel()
    keep = ROOT / "outputs" / "test_run"  # the first run's GIF and report stay there to look at
    shutil.rmtree(folder, ignore_errors=True)
    print("PASS" if ok else "FAIL", f"- {keep.relative_to(ROOT)}/run.gif, report.json")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main_test())
