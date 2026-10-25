"""Step 5 routes: start a sim run, stream its events (SSE) and live view (MJPEG), and serve its report.

main.py includes this router before it mounts the static files:

    from server.run_routes import build_run_router
    app.include_router(build_run_router(get_session=lookup, is_mock=lambda: mock_reason() is not None))

The routes never touch MuJoCo: the run's worker thread (tidybot/runner.py) owns the sim, and these
handlers only read the JPEG bytes and events it publishes.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Callable, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from tidybot.runner import FINISHED, Run, RunBusy, RunManager
from tidybot.session import SESSION_EXPIRED

SSE_POLL_S = 0.1
SSE_HEARTBEAT_S = 15.0
MJPEG_MAX_FPS = 15
MJPEG_TAIL_S = 0.5        # keep the stream open this long after the run ends, re-sending the final frame
NO_STORE = {"Cache-Control": "no-store"}


class RunBody(BaseModel):
    session_id: str


def build_run_router(*, get_session: Callable, is_mock: Callable[[], bool],
                     manager: Optional[RunManager] = None) -> APIRouter:
    """get_session(id) -> Session (raises KeyError or HTTPException 404 for unknown ids);
    is_mock() -> True when the run must use MockBrain (read on every request)."""
    runs = manager or RunManager()
    router = APIRouter()
    router.run_manager = runs  # for tests and the shutdown path

    def session_or_404(session_id: str):
        try:
            return get_session(session_id)
        except KeyError as e:
            raise HTTPException(404, e.args[0] if e.args else SESSION_EXPIRED) from None

    def run_or_404(session_id: str) -> Run:
        session_or_404(session_id)
        run = runs.get(session_id)
        if run is None:
            raise HTTPException(404, "This plan hasn't been run in the sim yet. Press Run in sim first.")
        return run

    @router.post("/api/run")
    def start_run(body: RunBody):
        s = session_or_404(body.session_id)
        if s.spec is None or not isinstance(s.spec, dict):
            raise HTTPException(400, "Confirm the plan first (Step 3). The sim needs an approved plan to run.")
        if not s.spec.get("objects"):
            raise HTTPException(400, "The plan has no objects for the twin. Analyze the photo again.")
        try:
            run = runs.start(s.id, s.spec, mock=bool(is_mock()), out_dir=s.dir)
        except RunBusy as e:
            raise HTTPException(409, str(e)) from None
        return {"ok": True, "run_id": run.id, "mode": "mock" if run.mock else "gemma",
                "steps": len(s.spec.get("steps", []))}

    @router.get("/api/run/{session_id}")
    def run_status(session_id: str):
        session_or_404(session_id)
        run = runs.get(session_id)
        return run.summary() if run else {"status": "idle"}

    @router.get("/api/events/{session_id}")
    async def events(session_id: str, request: Request):
        run = run_or_404(session_id)
        start = _resume_index(request.headers.get("last-event-id"), run.id)

        async def stream():
            i = start
            last_sent = time.monotonic()
            yield "retry: 2000\n\n"
            while True:
                new, finished = run.events_since(i)
                for e in new:
                    i += 1
                    yield f"id: {run.id}:{i}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"
                    last_sent = time.monotonic()
                    if e.get("type") in FINISHED:
                        return
                if finished:  # the final event is appended together with the status flip, so it was sent
                    return
                if await request.is_disconnected():
                    return
                if time.monotonic() - last_sent >= SSE_HEARTBEAT_S:
                    yield ": heartbeat\n\n"
                    last_sent = time.monotonic()
                await asyncio.sleep(SSE_POLL_S)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={**NO_STORE, "X-Accel-Buffering": "no"})

    @router.get("/stream/{session_id}")
    async def mjpeg(session_id: str, request: Request):
        run = run_or_404(session_id)

        async def stream():
            last_seq = -1
            period = 1.0 / MJPEG_MAX_FPS
            ended_at = None
            while True:
                t = time.monotonic()
                seq, jpeg, finished = run.latest_frame()
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    yield _part(jpeg)
                if finished:
                    ended_at = ended_at or t
                    if t - ended_at >= MJPEG_TAIL_S:
                        if jpeg is not None:
                            yield _part(jpeg)  # some browsers paint a part only when the next one starts
                        return
                if await request.is_disconnected():
                    return
                await asyncio.sleep(max(0.0, period - (time.monotonic() - t)))

        return StreamingResponse(stream(), media_type="multipart/x-mixed-replace; boundary=frame", headers=NO_STORE)

    @router.get("/api/report/{session_id}")
    def report(session_id: str):
        session_or_404(session_id)
        run = runs.get(session_id)
        if run is None or run.report is None:
            raise HTTPException(404, "There is no report yet. It appears when the run finishes.")
        return run.report

    return router


def _part(jpeg: bytes) -> bytes:
    return b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"


def _resume_index(last_event_id: Optional[str], run_id: str) -> int:
    """EventSource reconnects send the last id they saw ("<run_id>:<n>"): resume after it, same run only."""
    if not last_event_id:
        return 0
    rid, _, n = last_event_id.partition(":")
    return int(n) if rid == run_id and n.isdigit() else 0
