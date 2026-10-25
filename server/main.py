"""TidyBot web demo: photo + instruction -> Gemma 4 risk review -> confirmed plan -> sim spec.

Run:  uvicorn server.main:app --reload --port 8010   (then open http://localhost:8010)
Logic lives in tidybot/ (review, risk, sim_spec, session); this file only maps HTTP to it.
"""
import io
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # before tidybot.brain, which reads COORD_FORMAT at import time

import httpx  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from tidybot import brain  # noqa: E402
from tidybot.review import PlanError, build_analysis, build_plan, plan_recap  # noqa: E402
from tidybot.session import SESSION_ID_RE, Session, SessionStore, utc_now  # noqa: E402
from tidybot.sim_spec import build_spec, render_handoff  # noqa: E402

from server.run_routes import build_run_router  # noqa: E402

log = logging.getLogger("tidybot.server")

WEB = ROOT / "web"
OUTPUTS = ROOT / "outputs"
FIXTURE_PHOTO = ROOT / "fixtures" / "sample_desk.jpg"
FIXTURE_ANALYSIS = ROOT / "fixtures" / "sample_analysis.json"
FIXTURE_META = ("instruction", "model", "coord_format", "notes")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SIDE_PX = 1280
MAX_INSTRUCTION_CHARS = 500
ANALYZE_TIMEOUT_S = 120.0
MOCK_WARNING = "Mock mode: your photo was not analyzed; showing the sample desk"
SAMPLE_NOTICE = ("Gemma isn't available ({why}), so this is the sample desk's saved analysis for its own instruction. "
                 "Your instruction \"{instruction}\" was not used.")
FILES = {"photo.jpg": "image/jpeg", "analysis.json": "application/json",
         "sim_spec.json": "application/json", "sim_handoff.md": "text/markdown; charset=utf-8",
         "run.gif": "image/gif", "report.json": "application/json"}

app = FastAPI(title="TidyBot-Gemma", docs_url=None, redoc_url=None)
STORE = SessionStore(OUTPUTS)
_brains: dict[str, brain.GemmaBrain] = {}


# ---------------------------------------------------------------- modes and models
def mock_reason() -> Optional[str]:
    """Why the server can't call Gemma (read on every request, so tests can flip it)."""
    if os.environ.get("MOCK", "0").strip() == "1":
        return "MOCK=1"
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return "no API key"
    return None


def analysis_model() -> str:
    return os.environ.get("GEMMA_RISK_MODEL") or os.environ.get("GEMMA_MODEL") or "gemma-4-26b-a4b-it"


def get_brain(model: str) -> brain.GemmaBrain:
    if model not in _brains:
        _brains[model] = brain.GemmaBrain(model=model)
    return _brains[model]


def gemma_error(e: Exception) -> str:
    """Any failure while calling Gemma -> one readable sentence for the page (never a stack trace)."""
    from google.genai import errors

    if isinstance(e, TimeoutError | httpx.TimeoutException):
        return f"Gemma took longer than {ANALYZE_TIMEOUT_S:.0f} s. Try again or use the sample desk."
    if isinstance(e, errors.APIError):
        text = f"{e.status or ''} {e.message or ''}".lower()
        if e.code in (401, 403) or "api key" in text or "api_key" in text:
            return "The Gemini API rejected the key. Check GEMINI_API_KEY in .env."
        if e.code == 429:
            return "Rate limited by the Gemini API. Try again in a minute."
        if e.code in (500, 502, 503, 504):
            return f"Gemma is overloaded right now (HTTP {e.code}). Try again or use the sample desk."
        return f"The Gemini API returned an error (HTTP {e.code}). Try again or use the sample desk."
    if isinstance(e, ValueError) and "invalid JSON" in str(e):
        return "Gemma's reply wasn't valid JSON. Try again."
    if isinstance(e, httpx.TransportError | OSError):
        return "Couldn't reach the Gemini API. Check the internet connection, then try again."
    return "Something went wrong while Gemma analyzed the photo. Try again or use the sample desk."


# ---------------------------------------------------------------- helpers
def load_upload(data: bytes) -> Image.Image:
    """Upload bytes -> upright RGB photo, at most MAX_SIDE_PX on the long side; HTTPException 400 otherwise."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "That photo is larger than 10 MB. Use a smaller photo.")
    if not data:
        raise HTTPException(400, "The photo is empty. Take or choose a photo again.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        raise HTTPException(400, "That file isn't a photo the server can read. Use a JPEG or PNG.") from None
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX), Image.LANCZOS)
    return img


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_url(session_id: str, name: str) -> str:
    return f"/files/{session_id}/{name}"


def lookup(session_id: str) -> Session:
    try:
        return STORE.get(session_id)
    except KeyError as e:
        raise HTTPException(404, e.args[0]) from None


def finish_analysis(*, sid, folder, mode, model, instruction, size, raw, fmt, warnings, t0, notice=None,
                    sample_photo=False) -> dict:
    """Shared tail of every analyze: review the raw reply, store the session, write analysis.json."""
    analysis = build_analysis(raw, size, fmt)
    response = {
        "session_id": sid, "mode": mode, "model": model, "instruction": instruction, "notice": notice,
        "sample_photo": sample_photo,
        "image": {"url": file_url(sid, "photo.jpg"), "width": size[0], "height": size[1]},
        "desk_corners": analysis["desk_corners"], "mapping": analysis["mapping"],
        "desk_size_m": analysis["desk_size_m"], "scale": analysis["scale"], "summary": analysis["summary"],
        "objects": analysis["objects"], "gemma_raw": raw, "warnings": warnings + analysis["warnings"],
        "timing_s": round(time.monotonic() - t0, 1),
    }
    STORE.add(Session(id=sid, dir=folder, mode=mode, model=model, instruction=instruction,
                      image={"path": f"outputs/{sid}/photo.jpg", "width": size[0], "height": size[1]},
                      analysis=response))
    write_json(folder / "analysis.json", response)
    return response


def analyze_sample(mode: str, t0: float, typed: str = "") -> dict:
    """The saved analysis of the sample desk. `typed` = the user's instruction when it differs from the sample's:
    it can't be used without Gemma, so the response carries a notice saying so."""
    fixture = json.loads(FIXTURE_ANALYSIS.read_text(encoding="utf-8"))
    sid = STORE.new_id()
    folder = STORE.folder(sid)
    shutil.copyfile(FIXTURE_PHOTO, folder / "photo.jpg")
    shutil.copyfile(FIXTURE_ANALYSIS, folder / "gemma_raw.json")
    with Image.open(FIXTURE_PHOTO) as im:
        size = im.size
    raw = {k: v for k, v in fixture.items() if k not in FIXTURE_META}
    notice = SAMPLE_NOTICE.format(why=mock_reason() or "mock mode", instruction=typed) if typed else None
    return finish_analysis(sid=sid, folder=folder, mode=mode, model=fixture["model"],
                           instruction=fixture["instruction"], size=size, raw=raw, fmt=fixture["coord_format"],
                           warnings=([MOCK_WARNING] if mode == "mock" else []) + ([notice] if notice else []), t0=t0,
                           notice=notice, sample_photo=True)


def sample_instruction() -> str:
    return " ".join(json.loads(FIXTURE_ANALYSIS.read_text(encoding="utf-8"))["instruction"].split())


def run_gemma(photo: Image.Image, instruction: str, t0: float, sample_photo: bool = False) -> dict:
    """Real Gemma on `photo` with `instruction` -> the analyze response (502 with a readable detail on failure)."""
    sid = STORE.new_id()
    folder = STORE.folder(sid)
    photo.save(folder / "photo.jpg", quality=90)
    model = analysis_model()
    try:
        result = get_brain(model).analyze_scene(photo, instruction, timeout_s=ANALYZE_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001 - every Gemma failure becomes a readable 502
        detail = gemma_error(e)
        log.warning("analyze %s failed: %s: %s", sid, type(e).__name__, str(e)[:300])
        if detail.startswith("Something went wrong"):
            log.exception("unexpected analyze error")
        raise HTTPException(502, detail) from None
    raw = result["raw"]
    write_json(folder / "gemma_raw.json", {**raw, "instruction": instruction, "model": result["model"],
                                           "coord_format": result["coord_format"], "raw_text": result["raw_text"]})
    return finish_analysis(sid=sid, folder=folder, mode="gemma", model=result["model"], instruction=instruction,
                           size=photo.size, raw=raw, fmt=result["coord_format"], warnings=result["warnings"], t0=t0,
                           sample_photo=sample_photo)


# ---------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    reason = mock_reason()
    return {"mode": "mock" if reason else "gemma", "mock_reason": reason, "model": analysis_model(),
            "fallback_model": os.environ.get("GEMMA_MODEL")}


@app.post("/api/analyze")
def analyze(image: Optional[UploadFile] = File(None), instruction: str = Form(""), sample: bool = Form(False)):
    # Plain `def`: FastAPI runs it in its threadpool, so a 10-60 s Gemma call doesn't block the server.
    t0 = time.monotonic()
    instruction = " ".join(instruction.split())
    if len(instruction) > MAX_INSTRUCTION_CHARS:
        raise HTTPException(400, f"Keep the instruction under {MAX_INSTRUCTION_CHARS} characters.")
    if sample:
        # The user's own instruction always wins: a different one means a real Gemma call on the sample photo.
        typed = instruction if instruction and instruction.lower() != sample_instruction().lower() else ""
        if typed and not mock_reason():
            with Image.open(FIXTURE_PHOTO) as im:
                photo = im.convert("RGB")
            return run_gemma(photo, typed, t0, sample_photo=True)
        return analyze_sample("sample", t0, typed)
    if mock_reason():
        return analyze_sample("mock", t0)
    if image is None:
        raise HTTPException(400, "Add a photo of your desk first.")
    if not instruction:
        raise HTTPException(400, "Type or say what the robot should do first.")
    if image.content_type and not image.content_type.startswith("image/") \
            and image.content_type != "application/octet-stream":
        raise HTTPException(400, "That file isn't a photo. Use a JPEG or PNG.")
    return run_gemma(load_upload(image.file.read(MAX_UPLOAD_BYTES + 1)), instruction, t0)


class ChoicesBody(BaseModel):
    session_id: str
    choices: dict[str, str] = {}
    stacks: dict[str, bool] = {}   # {object_id: true} confirms an on_top_of stack; unconfirmed stacks go next_to


def plan_for(body: ChoicesBody):
    s = lookup(body.session_id)
    try:
        plan = build_plan(s.analysis["objects"], body.choices, body.stacks)
    except PlanError as e:
        raise HTTPException(422, str(e)) from None
    return s, plan


@app.post("/api/plan")
def plan_preview(body: ChoicesBody):
    """Step 3 recap. Same body and plan logic as /api/approve, but writes nothing."""
    _, plan = plan_for(body)
    return {"plan": plan, "recap": plan_recap(plan)}


@app.post("/api/approve")
def approve(body: ChoicesBody):
    s, plan = plan_for(body)
    with s.lock:
        now = utc_now()
        decisions = [{"object_id": e["object_id"], "name": e["name"], "default": e["default"],
                      "chosen": e["decision"], "decided_by": e["decided_by"], "at": now}
                     for e in sorted(plan["move"] + plan["skip"] + plan["leave"], key=lambda e: e["object_id"])]
        spec = build_spec(session_id=s.id, created_at=now, instruction=s.instruction, model=s.model,
                          image=s.image, analysis=s.analysis, plan=plan, decisions=decisions)
        handoff = render_handoff(spec)
        write_json(s.file("sim_spec.json"), spec)
        s.file("sim_handoff.md").write_text(handoff, encoding="utf-8")
        s.approvals.append({"at": now, "choices": body.choices, "stacks": body.stacks, "decisions": decisions})
        write_json(s.file("choices.json"), s.approvals)
        s.plan, s.spec = plan, spec
    return {
        "plan": plan, "recap": plan_recap(plan), "sim_spec": spec, "handoff_md": handoff,
        "files": {"sim_spec": file_url(s.id, "sim_spec.json"), "handoff": file_url(s.id, "sim_handoff.md")},
        "paths": {"sim_spec": f"outputs/{s.id}/sim_spec.json", "handoff": f"outputs/{s.id}/sim_handoff.md"},
    }


@app.get("/files/{session_id}/{name}")
def session_file(session_id: str, name: str):
    path = OUTPUTS / session_id / name
    if not SESSION_ID_RE.match(session_id) or name not in FILES or not path.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type=FILES[name], headers={"Cache-Control": "no-store"})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    log.exception("unexpected error on %s", request.url.path)
    return JSONResponse({"detail": "Something went wrong on the server. Try again."}, status_code=500)


# Step 5 (run in sim): POST /api/run, SSE /api/events/{id}, MJPEG /stream/{id}, /api/report/{id}.
app.include_router(build_run_router(get_session=lookup, is_mock=lambda: mock_reason() is not None))

# After the API routes, so /api/* and /files/* win over static files.
app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
