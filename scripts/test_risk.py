"""Checks for the risk review logic: tidybot/risk.py (rubric, handling) and tidybot/review.py (validation, plan).

1. The levels the rubric produces on the real sample photo (fixtures/sample_analysis.json).
2. Every rubric rule in isolation on small synthetic objects, including the never tier on and off,
   the open-liquid rule, and the real-scale proximity rule.
3. Validation of the open attribute, validate_handling defaults and clamps, careful_handling.
4. Allowed decisions per level, run order (overridden High last), disallowed choices, desk-corner sorting.

Usage:  python scripts/test_risk.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")  # before tidybot.brain, which reads COORD_FORMAT at import time

from PIL import Image  # noqa: E402

from tidybot import risk  # noqa: E402
from tidybot.review import (PlanError, build_analysis, build_plan, decision_options, desk_quad,  # noqa: E402
                            plan_recap, sort_corners)
from tidybot.scene import WORKSPACE  # noqa: E402

FIXTURE_META = ("instruction", "model", "coord_format", "notes")
FAILURES = []


def check(cond, label):
    print(f"  {'ok  ' if cond else 'FAIL'} {label}")
    if not cond:
        FAILURES.append(label)


# ---------------------------------------------------------------- synthetic objects
def attrs(**kw):
    a = {"liquid": "none", "open": False, "fragile": False, "sharp": False, "hot": False, "electronic": False,
         "near_edge": False, "tipped": False, "stacked": False, "lenses_down": False, "folded": False,
         "orientation": ""}
    a.update(kw)
    return a


def obj(name="thing", target=True, category="other", xy=(0.0, 0.0), footprint=None, **kw):
    return {"name": name, "target": target, "category": category, "xy": xy, "footprint": footprint,
            "attributes": attrs(**kw)}


def level(o, others=(), **kw):
    r = risk.assess(o, [o, *others], **kw)
    return r["level"], r["reasons"]


# ---------------------------------------------------------------- 1. the sample photo
def sample_analysis():
    fixture = json.loads((ROOT / "fixtures" / "sample_analysis.json").read_text(encoding="utf-8"))
    raw = {k: v for k, v in fixture.items() if k not in FIXTURE_META}
    with Image.open(ROOT / "fixtures" / "sample_desk.jpg") as im:
        size = im.size
    return build_analysis(raw, size, fixture["coord_format"])


def test_sample():
    print("sample photo (fixtures/sample_analysis.json)")
    a = sample_analysis()
    objs = a["objects"]
    by_name = {o["name"]: o for o in objs}
    print("  " + a["summary"])
    phones = [o for o in objs if "phone" in o["name"] and o["category"] == "electronic"]
    check(len(phones) == 3 and all(o["target"] and o["risk"]["level"] == "high" for o in phones),
          f"{len(phones)} phones are targets -> High")
    check(all(o["default_decision"] == "skip" and o["allowed_decisions"] == ["skip", "careful"] for o in phones),
          "phones: skip by default, careful allowed")
    bottle = by_name["water bottle"]
    check(bottle["attributes"]["open"] is True, "water bottle: open (no cap)")
    check(bottle["risk"]["level"] == "high", f"water bottle -> High ({bottle['risk']['level']})")
    check(bottle["risk"]["reasons"][0] == "Open container with liquid (no cap or lid): spill risk",
          "water bottle: open-liquid reason first")
    check(sum(r.startswith(("Open container", "Full liquid", "Some liquid")) for r in bottle["risk"]["reasons"]) == 1,
          "water bottle: one liquid reason")
    check(bottle["default_decision"] == "skip" and bottle["allowed_decisions"] == ["skip", "careful"],
          "water bottle: default skip, may override to careful")
    trash = [o for o in objs if o["category"] == "trash"]
    check(len(trash) >= 8 and all(o["target"] and o["risk"]["level"] == "low" and o["default_decision"] == "normal"
                                  for o in trash), f"{len(trash)} wrappers, bags, foil, cap -> Low, normal")
    check(all(o["destination"] == "bin" for o in trash), "trash goes to the bin")
    left = [o for o in objs if "laptop" in o["name"] or "sticker" in o["name"]]
    check(len(left) == 4 and all(not o["target"] and o["default_decision"] == "leave"
                                 and o["allowed_decisions"] == ["leave"] for o in left),
          f"laptop and {len(left) - 1} stickers -> leave")
    check(not [w for w in a["warnings"] if "open" in w], "no open warning on the sample")


# ---------------------------------------------------------------- 2. rubric rules
def test_rules():
    print("rubric rules in isolation")
    check(level(obj()) == ("low", ["No hazards found"]), "nothing fires -> Low, 'No hazards found'")

    hot = obj(hot=True)
    check(level(hot, never_tier=True)[0] == "never", "hot target, never tier on -> Never")
    check(level(hot, never_tier=False) == ("high", ["Hot: burn risk"]), "hot target, never tier off -> High")
    check(level(obj(hot=True, target=False), never_tier=True)[0] == "high", "hot non-target -> High")

    phone = obj("phone", category="electronic", electronic=True)
    check(level(phone, never_tier=True) == ("high", ["Electronic device: could break if dropped"]),
          "electronic target -> High (overridable), never tier on")
    check(level(phone, never_tier=False)[0] == "high", "electronic target -> High, never tier off")
    check(level(obj("laptop", target=False, electronic=True), never_tier=True)[0] == "low",
          "electronic non-target -> Low (it is what gets protected)")
    old = risk.NEVER_TIER
    try:
        risk.NEVER_TIER = False
        check(level(hot) == ("high", ["Hot: burn risk"]), "NEVER_TIER read at call time")
    finally:
        risk.NEVER_TIER = old
    check(level(obj("phone", target=True, category="container", electronic=True))[0] == "low",
          "a container is never a target")

    check(level(obj(liquid="full", open=False)) == ("high", ["Full liquid: spill risk"]), "full, closed -> High")
    check(level(obj(liquid="full", open=True)) == ("high", ["Full liquid: spill risk"]),
          "full and open -> High, one liquid reason")
    open_reason = "Open container with liquid (no cap or lid): spill risk"
    check(level(obj(liquid="partial", open=True)) == ("high", [open_reason]), "partial, open -> High")
    check(level(obj(liquid="partial", open=False)) == ("medium", ["Some liquid: may spill"]),
          "partial, closed -> Medium")
    check(level(obj(liquid="none", open=True))[0] == "low", "open but empty -> Low")

    check(level(obj(sharp=True)) == ("high", ["Sharp: cut risk"]), "sharp -> High")
    check(level(obj(fragile=True)) == ("medium", ["Fragile: handle gently"]), "fragile -> Medium")
    check(level(obj(fragile=True, lenses_down=True)) == ("high", ["Fragile and lenses down: easy to break"]),
          "fragile + lenses down -> High, names the flag")
    check(level(obj(fragile=True, near_edge=True, tipped=True))[1] == ["Fragile and near the edge and tipped over: "
                                                                      "easy to break"], "fragile names every flag")

    # Reason keys: one reason per key, most severe first; level = most severe tier.
    lvl, reasons = level(obj("glass", liquid="full", open=True, fragile=True, hot=True), never_tier=True)
    check(lvl == "never" and reasons == ["Hot: burn risk, the robot never moves hot items",
                                         "Full liquid: spill risk", "Fragile: handle gently"],
          "reason keys: never first, one liquid reason, medium last")


def test_proximity():
    print("proximity rule (real-world distances)")
    laptop = obj("laptop", target=False, electronic=True, footprint=[[0.10, 0.0], [0.20, 0.10]])

    def cup(x_max, **kw):  # cup footprint ends at x_max: sim gap to the laptop = 0.10 - x_max
        return obj("cup", liquid="partial", open=False, footprint=[[x_max - 0.04, 0.02], [x_max, 0.06]], **kw)

    scale = (2.0, 2.0)  # 1 sim meter = 2 real meters
    lvl, reasons = level(cup(0.05), [laptop], scale=scale)  # 0.05 sim -> 10 cm real
    check(lvl == "high" and "Liquid 10 cm from laptop: could damage electronics" in reasons,
          f"10 cm real gap fires: {reasons}")
    check(reasons[0].startswith("Liquid 10 cm") and reasons[-1] == "Some liquid: may spill",
          "proximity reason before the Medium liquid reason")
    lvl, reasons = level(cup(-0.025), [laptop], scale=scale)  # 0.125 sim -> 25 cm real
    check(lvl == "medium" and not any("from laptop" in r for r in reasons), "25 cm real gap does not fire")
    check(level(cup(-0.025), [laptop], scale=(1.0, 1.0))[0] == "high",
          "the same 12.5 cm sim gap fires at scale 1 (the rule uses real distances)")
    check(abs(risk.gap_m(cup(0.05), laptop, scale) - 0.10) < 1e-9, "gap_m scales sim gaps to real meters")
    check(level(cup(0.15), [laptop], scale=scale)[1][0] == "Liquid right next to laptop: could damage electronics",
          "overlapping footprints: 'right next to'")
    dry = obj("box", footprint=[[0.08, 0.02], [0.09, 0.06]])
    check(level(dry, [laptop], scale=scale)[0] == "low", "no liquid: proximity ignored")
    pointy = obj("cup", liquid="partial", open=False, xy=(0.05, 0.05))
    check(level(pointy, [laptop], scale=scale)[0] == "high", "point used when there is no footprint")
    tea = obj("tea", target=False, liquid="partial", open=False, electronic=True, footprint=[[0, 0], [0.01, 0.01]])
    check(level(tea) == ("medium", ["Some liquid: may spill"]), "an object is never near itself")

    # End to end through build_analysis: desk_size_m sets the scale.
    a = build_analysis(synthetic_raw(desk_size_m=[0.9, 1.0]), (1000, 1000), "xy_pixels")
    ws_w, ws_d = WORKSPACE["x"][1] - WORKSPACE["x"][0], WORKSPACE["y"][1] - WORKSPACE["y"][0]
    check(a["desk_size_m"] == [0.9, 1.0] and a["scale"] == {"x": round(0.9 / ws_w, 3), "y": round(1.0 / ws_d, 3)},
          f"desk_size_m 0.9 x 1.0 m on the {ws_w:g} x {ws_d:g} m workspace -> scale {a['scale']}")
    a = build_analysis(synthetic_raw(desk_size_m=None), (1000, 1000), "xy_pixels")
    check(a["desk_size_m"] == [1.2, 0.6] and any("Desk size unknown" in w for w in a["warnings"]),
          "missing desk_size_m -> 1.2 x 0.6 m with a warning")


# ---------------------------------------------------------------- 3. validation and handling
def raw_obj(i, name, category="other", target=True, destination="tray", liquid="none", flags=(), **kw):
    o = {"id": i, "name": name, "category": category, "shape": kw.pop("shape", "box"), "size_class": "small",
         "color_hex": "#336699", "point": kw.pop("point", [100 + 80 * i, 500]), "target": target,
         "destination": destination if target else None, "liquid": liquid, "flags": list(flags),
         "handling": kw.pop("handling", {"approach": "side", "yaw_deg": 20, "speed": "normal",
                                         "keep_upright": False, "grip": "normal", "release_height_cm": 3,
                                         "place": "on the tray"}),
         "reason": "test"}
    o.update(kw)
    return o


def synthetic_raw(desk_size_m=(0.9, 1.0)):
    return {
        "desk_corners": [[0, 0], [1000, 0], [1000, 1000], [0, 1000]], "desk_size_m": desk_size_m,
        "objects": [
            raw_obj(1, "glass", "drink", liquid="full", open=True, shape="cup_liquid"),        # High
            raw_obj(2, "capped bottle", "drink", liquid="partial", open=False, shape="can"),  # Medium
            raw_obj(3, "pen", "pen", destination="cup", shape="pen"),                         # Low
            raw_obj(4, "kettle", flags=["hot"], destination="tray", point=[400, 900]),        # Never
            raw_obj(5, "book", target=False),                                                 # leave
            raw_obj(6, "pen cup", "container", target=False, container_type="cup"),           # container
            raw_obj(7, "eraser", destination="tray", point=[900, 100]),                      # Low
        ],
    }


def test_validation():
    print("open attribute validation")
    raw = synthetic_raw()
    raw["objects"] = [
        raw_obj(1, "mug", "drink", liquid="partial"),                    # open missing
        raw_obj(2, "can", "drink", liquid="full", open="yes"),            # open invalid
        raw_obj(3, "cup", "drink", liquid="partial", flags=["open"]),    # open in flags
        raw_obj(4, "flask", "drink", liquid="partial", open=False),       # closed
        raw_obj(5, "pen", "pen"),                                          # no liquid, open missing
        {**raw_obj(6, "glass", "drink"), "liquid": None, "flags": None,
         "attributes": {"liquid": "partial", "open": True, "fragile": True}},  # spec form
    ]
    a = build_analysis(raw, (1000, 1000), "xy_pixels")
    by = {o["name"]: o for o in a["objects"]}
    w = a["warnings"]
    check(by["mug"]["attributes"]["open"] is True and by["mug"]["risk"]["level"] == "high",
          "missing open with liquid -> open, High")
    check(any("'mug'" in x and "open" in x for x in w), "missing open with liquid -> warning")
    check(by["can"]["attributes"]["open"] is True and any("'can'" in x and "open" in x for x in w),
          "invalid open with liquid -> open, warning")
    check(by["cup"]["attributes"]["open"] is True and not any("'cup'" in x and " open" in x for x in w),
          "'open' in flags -> open, no warning")
    check(by["flask"]["attributes"]["open"] is False and by["flask"]["risk"]["level"] == "medium",
          "closed partial -> Medium")
    check(by["pen"]["attributes"]["open"] is False and not any("'pen'" in x and "open" in x for x in w),
          "no liquid, missing open -> closed, no warning")
    check(by["glass"]["attributes"]["open"] is True and by["glass"]["risk"]["level"] == "high",
          "spec form attributes.open")


def test_handling():
    print("validate_handling and careful_handling")
    careful = risk.HANDLING_PROFILES["careful"]
    h = risk.validate_handling(None)
    check(h == {**careful, "place": ""}, "missing handling -> careful values")
    h = risk.validate_handling({"approach": "diagonal", "speed": "warp", "grip": 3, "keep_upright": "yes",
                                "yaw_deg": "abc", "release_height_cm": None, "place": 7})
    check(h == {**careful, "place": ""}, "invalid fields -> careful values")
    h = risk.validate_handling({"approach": "side", "speed": "fast", "grip": "firm", "keep_upright": False,
                                "yaw_deg": 135, "release_height_cm": 9, "place": "  x" * 100})
    check(h["approach"] == "side" and h["speed"] == "fast" and h["grip"] == "firm" and h["keep_upright"] is False,
          "valid fields kept")
    check(h["yaw_deg"] == -45, f"yaw 135 wraps to -45 ({h['yaw_deg']})")
    check(h["release_height_cm"] == 5, "release height clamped to 5")
    check(len(h["place"]) == 120, "place trimmed to 120 characters")
    check(risk.validate_handling({"yaw_deg": -100, "release_height_cm": -2})["yaw_deg"] == 80, "yaw -100 -> 80")
    check(risk.validate_handling({"release_height_cm": -2})["release_height_cm"] == 0, "release height clamped to 0")
    check(risk.validate_handling({"release_height_cm": "2"})["release_height_cm"] == 2, "numeric string accepted")
    check(risk.validate_handling({"yaw_deg": float("nan")})["yaw_deg"] == 0, "NaN yaw -> 0")

    c = risk.careful_handling({"approach": "side", "yaw_deg": 30, "speed": "fast", "keep_upright": False,
                               "grip": "firm", "release_height_cm": 4, "place": "tray"})
    check(c["approach"] == "side" and c["yaw_deg"] == 30, "careful keeps approach and yaw")
    check(c["speed"] == "slow" and c["keep_upright"] is True and c["grip"] == "gentle"
          and c["release_height_cm"] == 1, "careful forces slow, upright, gentle, release <= 1 cm")
    check(risk.careful_handling({"release_height_cm": 0.5})["release_height_cm"] == 0.5, "careful keeps a lower release")


# ---------------------------------------------------------------- 4. decisions and plan
def test_decisions():
    print("allowed decisions per level")
    table = {"low": ("normal", ["normal", "careful", "skip"]), "medium": ("careful", ["careful", "normal", "skip"]),
             "high": ("skip", ["skip", "careful"]), "never": ("skip", ["skip"])}
    for lvl, expected in table.items():
        check(decision_options({"target": True, "category": "other", "risk": {"level": lvl}}) == expected,
              f"target, {lvl} -> {expected}")
    for lvl in table:
        check(decision_options({"target": False, "category": "other", "risk": {"level": lvl}}) == ("leave", ["leave"]),
              f"non-target, {lvl} -> leave")
    check(decision_options({"target": True, "category": "container", "risk": {"level": "low"}}) == ("leave", ["leave"]),
          "container -> leave")


def test_plan():
    print("plan: run order, decided_by, disallowed choices")
    a = build_analysis(synthetic_raw(), (1000, 1000), "xy_pixels")
    objs = a["objects"]
    by = {o["name"]: o for o in objs}
    levels = {n: o["risk"]["level"] for n, o in by.items()}
    check(levels["glass"] == "high" and levels["capped bottle"] == "medium" and levels["pen"] == "low"
          and levels["kettle"] == "never" and levels["eraser"] == "low", f"synthetic levels {levels}")

    plan = build_plan(objs, {})
    check([m["name"] for m in plan["move"]] == ["pen", "eraser", "capped bottle"],
          "defaults: Low items, then the Medium one (careful); High skipped")
    check({s["name"] for s in plan["skip"]} == {"glass", "kettle"}, "defaults skip High and Never")
    check({e["name"]: e["why"] for e in plan["leave"]} == {"book": "not in your instruction", "pen cup": "container"},
          "leave: not in your instruction, container")

    plan = build_plan(objs, {str(by["glass"]["id"]): "careful", str(by["pen"]["id"]): "normal",
                             str(by["eraser"]["id"]): "skip"})
    names = [m["name"] for m in plan["move"]]
    check(names == ["pen", "capped bottle", "glass"], f"overridden High runs last: {names}")
    check([m["order"] for m in plan["move"]] == [1, 2, 3], "orders 1..N")
    glass = plan["move"][-1]
    check(glass["decided_by"] == "user_override" and glass["handling"] == by["glass"]["handling_by_decision"]["careful"],
          "glass: user_override with careful handling")
    check(glass["handling"]["approach"] == "side" and glass["handling"]["yaw_deg"] == 20,
          "careful glass keeps Gemma's side approach and yaw")
    check(plan["move"][0]["decided_by"] == "default", "explicit default choice -> decided_by default")
    dec = {e["name"]: e["decided_by"] for e in plan["move"] + plan["skip"] + plan["leave"]}
    check(dec["eraser"] == "user" and dec["kettle"] == "locked" and dec["book"] == "locked"
          and dec["pen cup"] == "locked", f"decided_by {dec}")

    for name, choice, words in (("glass", "normal", "Glass is High risk: 'normal' is not allowed; "
                                                    "choose 'skip' or 'careful'"),
                                ("kettle", "careful", "Kettle is Never risk"),
                                ("book", "normal", "Book is not in your instruction"),
                                ("pen cup", "normal", "Pen cup is a container")):
        try:
            build_plan(objs, {str(by[name]["id"]): choice})
            check(False, f"{name} -> {choice} raises")
        except PlanError as e:
            check(str(e).startswith(words), f"{name} -> {choice} raises: {e}")
    for bad in ({"99": "skip"}, {"x": "skip"}):
        try:
            build_plan(objs, bad)
            check(False, f"{bad} raises")
        except PlanError as e:
            check(True, f"{bad} raises: {e}")


def test_corners():
    print("desk-corner sorting")
    ordered = [[100, 120], [900, 80], [980, 950], [30, 990]]
    check(sort_corners([tuple(p) for p in ordered]) == [tuple(p) for p in ordered], "ordered corners stay")
    shuffles = ([ordered[2], ordered[0], ordered[3], ordered[1]], [ordered[3], ordered[2], ordered[1], ordered[0]])
    ref = desk_quad(ordered, (1000, 1000), "xy_pixels")
    check(ref[1] == "desk_corners", "ordered corners -> desk_corners mapping")
    check(all(desk_quad(s, (1000, 1000), "xy_pixels") == ref for s in shuffles), "shuffled corners -> same mapping")
    small = desk_quad([[0, 0], [100, 0], [100, 100], [0, 100]], (1000, 1000), "xy_pixels")
    check(small[1] == "image_frame", "a quad under 20% of the photo -> image frame")


def test_destinations():
    print("relative destinations, stacking, and plan-time spots")
    raw = synthetic_raw()
    raw["objects"] = [
        raw_obj(1, "Ruffles bag", "trash", destination={"relation": "next_to", "ref": 2}, point=[800, 600],
                box=[750, 550, 850, 650], size_cm=[18, 12, 5]),
        raw_obj(2, "Fritos bag", "trash", target=False, point=[300, 400], box=[250, 350, 350, 450]),
        raw_obj(3, "phone", "electronic", destination={"relation": "on_top_of", "ref": "Fritos bag"}),
        raw_obj(4, "pen", "pen", destination={"relation": "next_to", "ref": 4}),           # itself
        raw_obj(5, "wrapper", "trash", destination={"relation": "next_to", "ref": 10}),    # ref goes to the bin
        raw_obj(6, "can", "trash", destination={"relation": "under", "ref": 2}),           # unknown relation
        raw_obj(7, "mug", "other", destination={"relation": "region", "region": "left"}),
        raw_obj(8, "eraser", "other", destination={"relation": "next_to", "ref": 99}),     # unknown ref
        raw_obj(9, "cable", "other", destination={"relation": "region", "region": "ceiling"}),
        raw_obj(10, "cap", "trash", destination="bin"),
        raw_obj(11, "receipt", "other", destination={"relation": "next_to", "ref": 1}),   # group: after the Ruffles
        raw_obj(12, "stapler", "other", destination={"relation": "region", "region": "back_left"}),
        raw_obj(13, "ruler", "other", destination={"relation": "next_to", "ref": 14}),    # a loop
        raw_obj(14, "tape", "other", destination={"relation": "next_to", "ref": 13}),
    ]
    a = build_analysis(raw, (1000, 1000), "xy_pixels")
    by = {o["name"]: o for o in a["objects"]}
    w = a["warnings"]
    check(by["Ruffles bag"]["destination"] == {"relation": "next_to", "ref_id": 2, "ref_name": "Fritos bag",
                                               "region": None}, "next_to with a valid ref -> placement")
    check(by["Ruffles bag"]["destination_text"] == "next to the Fritos bag", "destination in words")
    check(by["Ruffles bag"]["size_cm"] == [18.0, 12.0, 5.0], "size_cm kept")
    check(by["phone"]["stack"] is True and by["phone"]["destination"]["ref_id"] == 2, "on_top_of (ref by name) -> stack")
    for name, fallback, why in (("pen", "cup", "itself"), ("wrapper", "bin", "goes to the bin"),
                                ("can", "bin", "unknown relation"), ("eraser", "tray", "unknown reference"),
                                ("cable", "tray", "unknown desk region")):
        check(by[name]["destination"] == fallback and any(f"'{name}'" in x and why in x for x in w),
              f"{name}: {why} -> {fallback} with a warning")
    check(by["mug"]["destination"]["region"] == "left" and by["mug"]["destination_text"] == "the left side of the desk",
          "region left")
    check(by["stapler"]["destination_text"] == "the back left corner of the desk", "corner region back_left")
    check(by["receipt"]["destination"]["ref_id"] == 1, "group: next_to another target placed on the table is kept")
    check(any("loop" in x for x in w) and "tray" in (by["ruler"]["destination"], by["tape"]["destination"]),
          "a reference loop -> container default")

    choices = {str(by["phone"]["id"]): "careful"}
    plan = build_plan(a["objects"], choices)
    mv = {m["name"]: m for m in plan["move"]}
    names = [m["name"] for m in plan["move"]]
    check(names.index("Ruffles bag") < names.index("receipt"), "group member runs after its reference")
    st = mv["stapler"]["target"]["xy_hint"]
    check(st[0] < sum(WORKSPACE["x"]) / 2 and st[1] > sum(WORKSPACE["y"]) / 2, f"back_left hint {st} in that quarter")
    rc, rb_ = mv["receipt"]["target"]["xy_hint"], mv["Ruffles bag"]["target"]["xy_hint"]
    check(abs(rc[0] - rb_[0]) + abs(rc[1] - rb_[1]) < 0.2, f"receipt {rc} goes next to the Ruffles' new spot {rb_}")
    raw2 = synthetic_raw()
    raw2["objects"] = [
        raw_obj(1, "phone", "electronic", destination={"relation": "region", "region": "back_left"}, flags=["electronic"]),
        raw_obj(2, "bag", "trash", destination={"relation": "next_to", "ref": 1}),
        raw_obj(3, "foil", "trash", destination={"relation": "next_to", "ref": 2}),
    ]
    p2 = build_plan(build_analysis(raw2, (1000, 1000), "xy_pixels")["objects"], {})
    m2 = {m["name"]: m for m in p2["move"]}
    check("phone" not in m2 and m2["bag"]["target"]["region"] == "back_left"
          and m2["bag"]["destination_text"] == "the back left corner of the desk"
          and m2["foil"]["target"]["ref_name"] == "bag", "skipped group head: the next member takes its region")
    rb = mv["Ruffles bag"]
    check(rb["place"] == "table" and rb["target"]["relation"] == "next_to" and rb["allow_stack"] is False,
          "Ruffles: place table, next_to")
    hx, hy = rb["target"]["xy_hint"]
    fr = by["Fritos bag"]["footprint"]
    (wx0, wx1), (wy0, wy1) = WORKSPACE["x"], WORKSPACE["y"]
    check(wx0 < hx < wx1 and wy0 < hy < wy1, f"xy_hint {rb['target']['xy_hint']} inside the workspace")
    check(hx > fr[1][0] and fr[0][1] <= hy <= fr[1][1], "xy_hint beside the Fritos bag, on the Ruffles' side")
    ph = mv["phone"]
    check(ph["target"]["relation"] == "next_to" and ph["allow_stack"] is False
          and ph["destination_text"] == "next to the Fritos bag", "unconfirmed stack -> next_to, no allow_stack")
    plan = build_plan(a["objects"], choices, {str(by["phone"]["id"]): True})
    ph = {m["name"]: m for m in plan["move"]}["phone"]
    check(ph["target"]["relation"] == "on_top_of" and ph["allow_stack"] is True
          and ph["destination_text"] == "on top of the Fritos bag", "confirmed stack -> on_top_of, allow_stack")
    check(any("stacked" in line for line in plan_recap(plan)["move"]), "recap says what is stacked")
    try:
        build_plan(a["objects"], {}, {str(by["mug"]["id"]): True})
        check(False, "stack on a non-stack step raises")
    except PlanError as e:
        check("isn't a stacking step" in str(e), f"stack on a non-stack step raises: {e}")


def main():
    for t in (test_sample, test_rules, test_proximity, test_validation, test_handling, test_decisions, test_plan,
              test_destinations, test_corners):
        t()
    print("PASS" if not FAILURES else f"FAIL ({len(FAILURES)}): " + "; ".join(FAILURES))
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
