"""Step 5 run manager: one worker thread per sim run, plus the bytes and events the web readers stream.

The worker thread builds the MuJoCo twin, runs the robot loop, and is the only code that touches MuJoCo
(macOS OpenGL contexts belong to the thread that made them). Readers (the SSE and MJPEG routes) only read
the JPEG bytes and the event history this module keeps under a lock.

    manager = RunManager()
    run = manager.start(session_id, spec, mock=True, out_dir=Path("outputs") / session_id)
    events, finished = run.events_since(0)       # non-blocking; or run.wait_events(i, timeout)
    seq, jpeg, finished = run.latest_frame()

Files written into out_dir when the run finishes: report.json and run.gif.
"""
from __future__ import annotations

import copy
import inspect
import io
import json
import logging
import os
import secrets
import threading
import time
import zlib
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # before tidybot.brain (imported in the worker), which reads COORD_FORMAT at import time

log = logging.getLogger("tidybot.runner")

JPEG_QUALITY = 80
GIF_MAX_FRAMES = 200
GIF_SIZE = (480, 360)     # GIF frames (the live view is 640x480)
GIF_SPEEDUP = 2.0         # short runs play this many times faster than sim time ...
GIF_FRAME_MS = (40, 200)  # ... within these per-frame delays, so a long run becomes a <= 40 s timelapse
GIF_FINAL_HOLD_MS = 2500  # the last frame (the final state) stays up this long before the GIF loops
LIVE_FRAME_DT_S = 0.04    # sim seconds between live frames (Sim's default frame_every=40 steps of 1 ms)
SLIP_PROB = 0.2
MAX_ACTIVE_RUNS = 2       # across sessions; each run holds a MuJoCo model and GL contexts
DEFAULT_GEMMA_MODEL = "gemma-4-26b-a4b-it"
FINISHED = ("done", "error")


class RunBusy(Exception):
    """A run can't start now (one is already running). The message is readable."""


class Run:
    """State of one sim run. Written by the worker thread; read by any number of web readers."""

    def __init__(self, session_id: str, out_dir: Path, *, mock: bool, seed: int):
        self.id = secrets.token_hex(4)
        self.session_id = session_id
        self.out_dir = Path(out_dir)
        self.mock = mock
        self.seed = seed
        self.status = "running"          # idle | running | done | error (a Run object is never idle)
        self.error: Optional[str] = None
        self.report: Optional[dict] = None
        self.started_at = time.time()
        self.finished_at: Optional[float] = None
        self.thread: Optional[threading.Thread] = None
        self._cond = threading.Condition()
        self._events: list[dict] = []
        self._jpeg: Optional[bytes] = None
        self._frame_seq = 0
        self._gif: list[bytes] = []      # zlib-compressed GIF_SIZE RGB frames (raw keeps GIF deltas small)
        self._gif_stride = 1             # keep every _gif_stride-th live frame for the GIF
        self._frames_seen = 0
        self._last_rgb = None            # the latest live frame, so the GIF always ends on the final state

    # ---------------------------------------------------------------- writer side (worker thread)
    def emit(self, event: dict) -> None:
        with self._cond:
            self._events.append(dict(event))
            self._cond.notify_all()

    def push_frame(self, rgb) -> None:
        """Live-camera RGB uint8 HxWx3 -> latest JPEG for the stream, and every Nth frame for the GIF."""
        img = Image.fromarray(rgb)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY)
        with self._cond:
            self._jpeg = buf.getvalue()
            self._frame_seq += 1
            self._cond.notify_all()
        self._last_rgb = img
        if self._frames_seen % self._gif_stride == 0:
            self._gif.append(_pack(img))
            if len(self._gif) >= GIF_MAX_FRAMES:  # keep the GIF evenly spaced over the whole run
                self._gif = self._gif[::2]
                self._gif_stride *= 2
        self._frames_seen += 1

    def finish(self, status: str, event: dict, *, report: Optional[dict] = None, error: Optional[str] = None) -> None:
        """Mark the run done or failed and append its final event, atomically (readers never see one without the other)."""
        with self._cond:
            self.status, self.report, self.error = status, report, error
            self.finished_at = time.time()
            self._events.append(dict(event))
            self._cond.notify_all()

    def write_gif(self, path: Path) -> int:
        """Write the kept frames (plus the final one) as a looping GIF -> number of frames."""
        packed = list(self._gif)
        if self._last_rgb is not None:
            packed.append(_pack(self._last_rgb))
        self._gif = []
        if not packed:
            return 0
        frames = [_unpack(b) for b in packed]
        # One palette for every frame (from a montage of samples): unchanged pixels keep their index, so
        # the GIF stores only what moved. No dithering, which would make the static scene shimmer.
        picks = sorted({round(i * (len(frames) - 1) / 11) for i in range(12)})
        w, h = GIF_SIZE
        montage = Image.new("RGB", (w, h * len(picks)))
        for k, i in enumerate(picks):
            montage.paste(frames[i], (0, h * k))
        palette = montage.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
        lo, hi = GIF_FRAME_MS
        ms = min(hi, max(lo, round(self._gif_stride * LIVE_FRAME_DT_S * 1000 / GIF_SPEEDUP)))
        durations = [ms] * (len(frames) - 1) + [GIF_FINAL_HOLD_MS]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
        return len(frames)

    # ---------------------------------------------------------------- reader side (any thread)
    @property
    def finished(self) -> bool:
        return self.status in FINISHED

    def events_since(self, index: int) -> tuple[list[dict], bool]:
        """Events from `index` on, and whether the run has finished (non-blocking)."""
        with self._cond:
            return self._events[index:], self.status in FINISHED

    def wait_events(self, index: int, timeout: float = 15.0) -> tuple[list[dict], bool]:
        """Like events_since, but waits up to `timeout` seconds for something new."""
        with self._cond:
            self._cond.wait_for(lambda: len(self._events) > index or self.status in FINISHED, timeout)
            return self._events[index:], self.status in FINISHED

    def latest_frame(self) -> tuple[int, Optional[bytes], bool]:
        """(frame counter, JPEG bytes or None, finished)."""
        with self._cond:
            return self._frame_seq, self._jpeg, self.status in FINISHED

    def summary(self) -> dict:
        with self._cond:
            return {"run_id": self.id, "status": self.status, "events": len(self._events),
                    "frames": self._frame_seq, "error": self.error, "report": self.report}


def _pack(img: Image.Image) -> bytes:
    return zlib.compress(img.resize(GIF_SIZE, Image.BILINEAR).tobytes(), 1)


def _unpack(data: bytes) -> Image.Image:
    return Image.frombytes("RGB", GIF_SIZE, zlib.decompress(data))


def readable_error(e: BaseException) -> str:
    """Any failure inside a run -> one sentence for the page (the traceback stays in the server log)."""
    try:
        from google.genai import errors as genai_errors
    except ImportError:  # pragma: no cover - google-genai is a hard dependency
        genai_errors = None
    if genai_errors is not None and isinstance(e, genai_errors.APIError):
        text = f"{e.status or ''} {e.message or ''}".lower()
        if e.code in (401, 403) or "api key" in text or "api_key" in text:
            return "The Gemini API rejected the key, so Gemma couldn't watch the robot. Check GEMINI_API_KEY in .env."
        if e.code == 429:
            return "Rate limited by the Gemini API in the middle of the run. Try again in a minute."
        if e.code in (500, 502, 503, 504):
            return f"Gemma is overloaded right now (HTTP {e.code}), so the run stopped. Try again."
        return f"The Gemini API returned an error (HTTP {e.code}), so the run stopped. Try again."
    if isinstance(e, TimeoutError):
        return "Gemma took too long to answer, so the run stopped. Try again."
    if isinstance(e, NotImplementedError):
        return "The robot loop isn't finished on this server yet, so the run couldn't start."
    if isinstance(e, (ConnectionError, OSError)) and not isinstance(e, FileNotFoundError):
        return "Couldn't reach the Gemini API during the run. Check the internet connection, then try again."
    return "The simulation stopped because of an error on the server. Try again; the server log has the details."


def _make_sim(spec, *, seed, on_frame, realtime):
    from tidybot.sim import Sim

    kw = {}
    if realtime and "realtime" in inspect.signature(Sim.__init__).parameters:
        kw["realtime"] = realtime
    # "live" frames the arm, workspace, and containers closer than the onboarding "fixed" camera.
    return Sim.from_spec(spec, slip_prob=SLIP_PROB, seed=seed, on_frame=on_frame, live_camera="live", **kw)


def _make_brain(sim, *, mock):
    from tidybot import brain  # after load_dotenv (module top)

    if mock:
        return brain.MockBrain(sim)
    return brain.GemmaBrain(model=os.environ.get("GEMMA_MODEL") or DEFAULT_GEMMA_MODEL)


def _run_episode(sim, brain_, spec, on_event):
    from tidybot.agent import run_episode

    return run_episode(sim, brain_, spec, on_event=on_event)


class RunManager:
    """Starts runs and keeps the latest one per session. The factories are injectable for tests."""

    def __init__(self, *, make_sim: Callable = _make_sim, make_brain: Callable = _make_brain,
                 run_episode: Callable = _run_episode, realtime: Optional[float] = None):
        self._make_sim, self._make_brain, self._run_episode = make_sim, make_brain, run_episode
        self._realtime = realtime
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()

    @property
    def realtime(self) -> float:
        """>0 paces sim time to wall time (1 = real speed, so the live view looks natural); 0 = as fast as possible."""
        if self._realtime is not None:
            return self._realtime
        try:
            return max(0.0, float(os.environ.get("SIM_REALTIME", "1")))
        except ValueError:
            return 1.0

    def get(self, session_id: str) -> Optional[Run]:
        with self._lock:
            return self._runs.get(session_id)

    def status(self, session_id: str) -> str:
        run = self.get(session_id)
        return run.status if run else "idle"

    def start(self, session_id: str, spec: dict, *, mock: bool, out_dir, seed: Optional[int] = None) -> Run:
        """Launch a run in its own thread -> Run. RunBusy if this session (or too many others) is running."""
        with self._lock:
            current = self._runs.get(session_id)
            if current and not current.finished:
                raise RunBusy("The robot is already running this plan. Wait for it to finish.")
            active = sum(1 for r in self._runs.values() if not r.finished)
            if active >= MAX_ACTIVE_RUNS:
                raise RunBusy("The simulator is busy with another run. Try again when it finishes.")
            run = Run(session_id, out_dir, mock=mock, seed=secrets.randbelow(1_000_000) if seed is None else seed)
            self._runs[session_id] = run
        run.out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("report.json", "run.gif"):  # never serve a previous run's files as this run's
            (run.out_dir / name).unlink(missing_ok=True)
        spec = copy.deepcopy(spec)
        run.thread = threading.Thread(target=self._work, args=(run, spec), name=f"sim-run-{session_id}", daemon=True)
        run.thread.start()
        return run

    def _work(self, run: Run, spec: dict) -> None:
        t0 = time.monotonic()
        sim = None
        held_done: list[dict] = []

        def on_event(e: dict) -> None:
            if e.get("type") == "done":  # re-sent after report.json and run.gif are on disk
                held_done.append(e)
            elif e.get("type") != "error":
                run.emit(e)

        try:
            n = len(spec.get("steps", []))
            run.emit({"type": "status", "phase": "building",
                      "text": f"Building the digital twin ({len(spec.get('objects', []))} objects)"})
            sim = self._make_sim(spec, seed=run.seed, on_frame=run.push_frame, realtime=self.realtime)
            self._push_still(run, sim)
            brain_ = self._make_brain(sim, mock=run.mock)
            run.emit({"type": "status", "phase": "running",
                      "text": f"Running {n} step{'' if n == 1 else 's'} with {'the mock brain' if run.mock else 'Gemma 4'}"})
            report = self._run_episode(sim, brain_, spec, on_event)
            if report is None and held_done:
                report = held_done[-1].get("report")
            if not isinstance(report, dict):
                raise TypeError(f"run_episode returned {type(report).__name__}, expected the report dict")
            self._push_still(run, sim)
            report = {**report, "session_id": run.session_id, "run_id": run.id, "seed": run.seed,
                      "brain": "mock" if run.mock else "gemma", "files": {"report": "report.json", "gif": "run.gif"}}
            report.setdefault("wall_time_s", round(time.monotonic() - t0, 1))
            run.out_dir.mkdir(parents=True, exist_ok=True)
            gif_frames = run.write_gif(run.out_dir / "run.gif")
            report["gif_frames"] = gif_frames
            if not gif_frames:
                report["files"].pop("gif")
            (run.out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
            log.info("run %s/%s done in %.1f s: %d gif frames", run.session_id, run.id, time.monotonic() - t0, gif_frames)
            run.finish("done", {"type": "done", "report": report}, report=report)
        except Exception as e:  # noqa: BLE001 - every failure becomes a readable error event
            log.exception("run %s/%s failed", run.session_id, run.id)
            text = readable_error(e)
            run.finish("error", {"type": "error", "text": text}, error=text)
        finally:
            if sim is not None and hasattr(sim, "close"):
                try:
                    sim.close()
                except Exception:  # noqa: BLE001 - closing GL contexts must never mask the result
                    log.warning("closing the sim failed", exc_info=True)

    @staticmethod
    def _push_still(run: Run, sim) -> None:
        """Show the scene before the arm moves and after it parks (on_frame only fires during motion)."""
        render = getattr(sim, "render", None)
        if render is None:
            return
        camera = getattr(sim, "live_camera", "fixed")
        w, h = getattr(sim, "live_size", (640, 480))
        run.push_frame(render(camera, w, h))
