"""Checks for the web demo server (server/main.py) with FastAPI's TestClient, mock mode forced (no Gemma calls).

1. The page and /api/health.
2. The sample flow: analyze (sample=true) -> plan -> approve, with the uncapped water bottle overridden to careful.
3. A synthetic High case put into the session store directly: High -> careful works, High -> normal is a 422.
4. File serving: only the four public files of a real session; traversal and unknown names are 404.

Usage:  python scripts/test_web.py
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MOCK"] = "1"  # never call Gemma from this check, whatever .env says

from fastapi.testclient import TestClient  # noqa: E402

from server import main  # noqa: E402  (loads .env before tidybot.brain)
from tidybot import brain  # noqa: E402
from tidybot.review import build_analysis  # noqa: E402
from tidybot.session import Session  # noqa: E402

SIX_FILES = ("photo.jpg", "gemma_raw.json", "analysis.json", "choices.json", "sim_spec.json", "sim_handoff.md")
FAILURES = []
CREATED = []


def check(cond, label):
    print(f"  {'ok  ' if cond else 'FAIL'} {label}")
    if not cond:
        FAILURES.append(label)


def analyze_sample(client):
    r = client.post("/api/analyze", data={"sample": "true"})
    assert r.status_code == 200, r.text
    CREATED.append(r.json()["session_id"])
    return r.json()


def test_page(client):
    print("page and health")
    r = client.get("/")
    check(r.status_code == 200 and "text/html" in r.headers["content-type"] and "<title>" in r.text
          and "app.js" in r.text, f"GET / -> {r.status_code}, the page")
    for path in ("/app.js", "/style.css"):
        check(client.get(path).status_code == 200, f"GET {path} -> 200")
    check(all(f'data-preset="{k}"' in r.text for k in ("clean", "category", "side")) and 'id="preset-side"' in r.text
          and all(f'value="{v}"' in r.text for v in ("left", "right", "back", "front", "back_left", "back_right",
                                                    "front_left", "front_right")), "Step 1 presets with the side picker")
    h = client.get("/api/health").json()
    check(h["mode"] == "mock" and h["mock_reason"] == "MOCK=1", f"health reports mock mode: {h}")


def test_sample_flow(client):
    print("sample flow")
    a = analyze_sample(client)
    sid = a["session_id"]
    by = {o["name"]: o for o in a["objects"]}
    check(a["mode"] == "sample" and len(a["objects"]) == 16, f"sample: mode {a['mode']}, {len(a['objects'])} objects")
    levels = {n: (o["risk"]["level"], o["default_decision"]) for n, o in by.items()}
    phones = [n for n, o in by.items() if "phone" in n]
    check(len(phones) == 3 and all(levels[n] == ("high", "skip") for n in phones), "phones -> High, skip")
    check(levels["water bottle"] == ("high", "skip"), f"water bottle -> High, skip ({levels['water bottle']})")
    check(by["water bottle"]["attributes"]["open"] is True, "water bottle is open")
    trash = [n for n, o in by.items() if o["category"] == "trash"]
    check(all(levels[n] == ("low", "normal") for n in trash), f"{len(trash)} trash items -> Low, normal")
    left = [n for n in by if "laptop" in n or "sticker" in n]
    check(len(left) == 4 and all(levels[n] == ("low", "leave") for n in left), "laptop and stickers -> leave")
    check(not any("open" in w for w in a["warnings"]), "no open warnings")

    # The mock path (no sample flag, no photo) also shows the sample desk, with a warning.
    r = client.post("/api/analyze", data={"instruction": "tidy"})
    CREATED.append(r.json().get("session_id"))
    check(r.status_code == 200 and r.json()["mode"] == "mock" and main.MOCK_WARNING in r.json()["warnings"],
          "analyze without sample in mock mode -> sample desk with the mock warning")

    # "Use sample desk" with the user's own instruction: without Gemma (mock), a notice says it was not used.
    mine = "move the Ruffles bag next to the Fritos"
    r = client.post("/api/analyze", data={"sample": "true", "instruction": mine})
    CREATED.append(r.json().get("session_id"))
    n = r.json().get("notice") or ""
    check(r.status_code == 200 and r.json()["mode"] == "sample" and mine in n and "was not used" in n
          and n in r.json()["warnings"], f"sample + own instruction in mock mode -> notice ({n[:60]}...)")
    r = client.post("/api/analyze", data={"sample": "true", "instruction": a["instruction"]})
    CREATED.append(r.json().get("session_id"))
    check(r.status_code == 200 and r.json()["notice"] is None, "sample + the sample's own instruction -> no notice")
    check(a["notice"] is None and a["sample_photo"] is True, "plain sample -> no notice")
    r = client.post("/api/plan", json={"session_id": sid, "choices": {}, "stacks": {"99": True}})
    check(r.status_code == 422, "stack for an unknown object -> 422")

    bottle = by["water bottle"]["id"]
    choices = {str(bottle): "careful"}
    plan = client.post("/api/plan", json={"session_id": sid, "choices": choices})
    approve = client.post("/api/approve", json={"session_id": sid, "choices": choices})
    check(plan.status_code == 200 and approve.status_code == 200, "plan and approve -> 200")
    check(plan.json()["plan"] == approve.json()["plan"], "plan and approve agree")
    spec = approve.json()["sim_spec"]
    steps = spec["steps"]
    last = steps[-1]
    check(last["object_id"] == bottle and last["decision"] == "careful", f"the bottle is the last step ({len(steps)} steps)")
    h = last["handling"]
    check(h["speed"] == "slow" and h["grip"] == "gentle" and h["keep_upright"] is True and h["release_height_cm"] <= 1,
          f"careful handling: {h}")
    check(h["approach"] == by["water bottle"]["handling"]["approach"] == "side", "keeps Gemma's side approach")
    spec_by = {o["id"]: o for o in spec["objects"]}
    check(spec_by[bottle]["attributes"]["open"] is True and spec_by[bottle]["sim_hints"].get("open") is True,
          "sim_spec passes open through")
    check(spec_by[bottle]["decided_by"] == "user_override", "bottle decided_by user_override")
    step_ids = {s["object_id"] for s in steps}
    skipped = [o for o in spec["objects"] if o["decision"] == "skip"]
    check(len(skipped) == 3 and all(o["id"] not in step_ids and not o["move"] for o in skipped),
          "skipped phones are in objects but not in steps")
    left_ids = {o["id"] for o in spec["objects"] if o["decision"] == "leave"}
    check(len(left_ids) == 4 and not (left_ids & step_ids), "left items are in objects but not in steps")
    check(len(steps) == len(trash) + 1 and [s["order"] for s in steps] == list(range(1, len(steps) + 1))
          and {s["object_id"] for s in steps[:-1]} == {by[n]["id"] for n in trash},
          f"{len(steps)} steps: the {len(trash)} Low trash items, then the bottle")
    check(set(spec["containers"]) == {"cup", "bin", "tray"}, "cup, bin, tray containers")
    check(all(st["place"] in ("cup", "bin", "tray") and "target" not in st and st["allow_stack"] is False
              for st in steps), "container steps: place is the container, no target")
    check(all(len(o["box_px"]) == 4 and len(o["point_px"]) == 2 and len(o["size_m"]) == 3 for o in spec["objects"]),
          "every spec object has box_px, point_px, size_m")
    check(spec["source_image"]["path"] == f"outputs/{sid}/photo.jpg" and (main.ROOT / spec["source_image"]["path"]).is_file(),
          "source_image.path points at the stored photo")
    folder = main.OUTPUTS / sid
    missing = [f for f in SIX_FILES if not (folder / f).is_file()]
    check(not missing, f"all six files on disk ({', '.join(missing) or 'none missing'})")
    check(approve.json()["paths"]["sim_spec"] == f"outputs/{sid}/sim_spec.json", "paths point into outputs/")
    check("Build the MuJoCo twin" in approve.json()["handoff_md"], "handoff markdown")

    r = client.post("/api/approve", json={"session_id": sid, "choices": {str(bottle): "normal"}})
    check(r.status_code == 422 and "High risk" in r.json()["detail"], f"bottle High -> normal: 422 ({r.json()['detail']})")
    phone = by[phones[0]]["id"]
    r = client.post("/api/plan", json={"session_id": sid, "choices": {str(phone): "careful"}})
    check(r.status_code == 200 and phone in [m["object_id"] for m in r.json()["plan"]["move"]],
          "phone High -> careful: allowed, moves")
    r = client.post("/api/plan", json={"session_id": sid, "choices": {str(phone): "normal"}})
    check(r.status_code == 422, "phone High -> normal: 422")
    r = client.post("/api/plan", json={"session_id": "0123456789ab", "choices": {}})
    check(r.status_code == 404, "unknown session -> 404")

    # The fixture's points don't depend on COORD_FORMAT in the environment.
    old_env, old_fmt = os.environ.get("COORD_FORMAT"), brain.COORD_FORMAT
    try:
        os.environ["COORD_FORMAT"] = brain.COORD_FORMAT = "yx_1000"
        b = analyze_sample(client)
    finally:
        brain.COORD_FORMAT = old_fmt
        if old_env is None:
            os.environ.pop("COORD_FORMAT", None)
        else:
            os.environ["COORD_FORMAT"] = old_env
    check([o["point"] for o in b["objects"]] == [o["point"] for o in a["objects"]],
          "sample points don't move when COORD_FORMAT changes")
    return sid


def test_synthetic_high(client):
    print("synthetic High case (session put into the store)")
    raw = {
        "desk_corners": [[0, 0], [1000, 0], [1000, 1000], [0, 1000]], "desk_size_m": [0.9, 1.0],
        "objects": [
            {"id": 1, "name": "full glass", "category": "drink", "shape": "cup_liquid", "point": [300, 300],
             "target": True, "destination": "tray", "liquid": "full", "open": True, "flags": ["fragile"],
             "handling": {"approach": "side", "yaw_deg": 0, "speed": "slow", "keep_upright": True, "grip": "gentle",
                          "release_height_cm": 1, "place": "tray"}},
            {"id": 2, "name": "eyeglasses", "category": "glasses", "shape": "glasses", "point": [600, 300],
             "target": True, "destination": "tray", "liquid": "none", "flags": ["fragile", "lenses_down"],
             "endpoints": [[560, 300], [640, 310]]},
            {"id": 3, "name": "pen", "category": "pen", "shape": "pen", "point": [500, 700], "target": True,
             "destination": "cup", "liquid": "none", "flags": []},
            {"id": 4, "name": "pen cup", "category": "container", "container_type": "cup", "shape": "can",
             "point": [800, 800], "target": False, "liquid": "none", "flags": []},
        ],
    }
    analysis = build_analysis(raw, (1000, 1000), "xy_pixels")
    sid = main.STORE.new_id()
    folder = main.STORE.folder(sid)
    CREATED.append(sid)
    shutil.copyfile(main.FIXTURE_PHOTO, folder / "photo.jpg")
    main.STORE.add(Session(id=sid, dir=folder, mode="sample", model="synthetic", instruction="tidy the desk",
                           image={"path": f"outputs/{sid}/photo.jpg", "width": 1000, "height": 1000},
                           analysis={**analysis, "session_id": sid}))
    levels = {o["name"]: o["risk"]["level"] for o in analysis["objects"]}
    check(levels == {"full glass": "high", "eyeglasses": "high", "pen": "low", "pen cup": "low"}, f"levels {levels}")

    r = client.post("/api/approve", json={"session_id": sid, "choices": {"1": "normal"}})
    check(r.status_code == 422 and r.json()["detail"].startswith("Full glass is High risk"),
          f"High -> normal: 422 ({r.json()['detail']})")
    r = client.post("/api/approve", json={"session_id": sid, "choices": {"1": "careful"}})
    check(r.status_code == 200, "High -> careful: 200")
    spec = r.json()["sim_spec"]
    check([s["pick"] for s in spec["steps"]] == ["pen", "full glass"], "glass last, eyeglasses skipped by default")
    check(any(o["name"] == "eyeglasses" and not o["move"] for o in spec["objects"]), "eyeglasses in objects only")
    check(all(o["name"] != "pen cup" for o in spec["objects"]) and spec["containers"]["cup"]["source"] == "photo"
          and spec["containers"]["cup"]["object_id"] == 4, "pen cup only under containers")
    return sid


def test_files(client, sid):
    print("file serving")
    check(client.get(f"/files/{sid}/photo.jpg").status_code == 200, "photo.jpg -> 200")
    check(client.get(f"/files/{sid}/sim_spec.json").status_code == 200, "sim_spec.json -> 200")
    for path in (f"/files/{sid}/..%2F..%2F.env", f"/files/{sid}/%2E%2E%2F%2E%2E%2F.env", f"/files/{sid}/.env",
                 f"/files/{sid}/gemma_raw.json", f"/files/{sid}/choices.json", f"/files/{sid}/nope.txt",
                 "/files/not-a-session/photo.jpg", "/files/0123456789ab/photo.jpg", "/..%2F.env", "/.env"):
        r = client.get(path)
        check(r.status_code == 404 and "GEMINI" not in r.text, f"{path} -> {r.status_code}")


def main_():
    with TestClient(main.app) as client:
        try:
            test_page(client)
            sid = test_sample_flow(client)
            test_synthetic_high(client)
            test_files(client, sid)
        finally:
            for s in CREATED:
                if s and main.SESSION_ID_RE.match(s):
                    shutil.rmtree(main.OUTPUTS / s, ignore_errors=True)
    print("PASS" if not FAILURES else f"FAIL ({len(FAILURES)}): " + "; ".join(FAILURES))
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main_())
