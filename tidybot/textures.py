"""Photo textures for the twin: each object's top face shows its own crop of the desk photo, and an inpainted
photo of the desk lies under the objects as a mat over WORKSPACE. Ported from Justin Yoo's origin/b/photo-to-twin
(tidybot/real2sim.py: GrabCut segment, _long_axis, crop_texture, TEX_GAIN, the inpainted desk mat).

Inputs come from the sim spec: source_image.path, per object box_px / point_px (pixels in that image; the older
source_px {"box", "point"} works too), frame.desk_corners_px (the homography the analysis used).

    tex = build_textures(spec, layout)   # -> {"objects": {body_name: png}, "mat": {...} | None, "warnings": [...]}

Everything degrades gracefully: no photo, no box, or a failed segmentation -> that object keeps its plain color.
Textures are cached in outputs/<session_id>/tex/ (a temp dir when the spec has no session id).
"""
import hashlib
import math
import tempfile
from pathlib import Path

import numpy as np

from .scene import BAG_WORDS, ROOT, WORKSPACE

TEX_GAIN = 0.80        # the twin's lights brighten a flat top face; pre-darken so renders match the photo
MAX_TEX_PX = 384
MAT_PX_PER_M = 2000    # desk mat resolution (0.45 x 0.5 m workspace -> 900 x 1000 px)
TEXTURED_KINDS = ("box",)
CACHE_VERSION = "v2"


def _gain(a):
    return np.clip(a.astype(np.float32) * TEX_GAIN, 0, 255).astype(np.uint8)


def segment(img, box, fg_pt, bg_pts, iters=4):
    """GrabCut inside an (expanded) box -> object contour (N, 2) in image pixels, or None (ported)."""
    import cv2

    H, W = img.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw < 4 or bh < 4:
        return None
    pad = 0.12
    rx0, ry0 = int(max(0, x0 - pad * bw)), int(max(0, y0 - pad * bh))
    rx1, ry1 = int(min(W, x1 + pad * bw)), int(min(H, y1 + pad * bh))
    roi = img[ry0:ry1, rx0:rx1]
    if roi.size == 0:
        return None
    k = min(1.0, 300 / max(roi.shape[:2]))
    small = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else roi.copy()
    mask = np.full(small.shape[:2], cv2.GC_BGD, np.uint8)
    bx0, by0 = int((x0 - rx0) * k), int((y0 - ry0) * k)
    bx1, by1 = int((x1 - rx0) * k), int((y1 - ry0) * k)
    mask[by0:by1, bx0:bx1] = cv2.GC_PR_FGD
    r = max(2, int(0.08 * min(bw, bh) * k))
    for (px, py) in bg_pts:  # other objects' centers: definitely not this object
        cv2.circle(mask, (int((px - rx0) * k), int((py - ry0) * k)), r, cv2.GC_BGD, -1)
    if fg_pt is not None:
        cv2.circle(mask, (int((fg_pt[0] - rx0) * k), int((fg_pt[1] - ry0) * k)), r, cv2.GC_FGD, -1)
    try:
        cv2.grabCut(small, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < 0.25 * max(1, (bx1 - bx0) * (by1 - by0)):  # failed (e.g. transparent)
        return None
    cnts, _ = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32) / k + np.array([rx0, ry0], np.float32)


def _long_axis(rect):
    """cv2.minAreaRect -> center, long px, short px, unit vector of the long axis in image coords (ported)."""
    (cx, cy), (w, h), ang = rect
    a = np.deg2rad(ang)
    e = np.array([np.cos(a), np.sin(a)])
    if h > w:
        w, h, e = h, w, np.array([-e[1], e[0]])
    return np.array([cx, cy]), w, h, e


def crop_texture(img, center, L, S, e, max_px=MAX_TEX_PX):
    """Photo crop of an oriented rect laid out for a MuJoCo box: right = local +x (long axis), top = local +y.
    Image y points down while world y points up, hence up_img = (e_y, -e_x) (ported)."""
    up = np.array([e[1], -e[0]])
    c, hl, hs = np.asarray(center, float), e * L / 2, up * S / 2
    return warp_quad(img, [c - hl + hs, c + hl + hs, c + hl - hs, c - hl - hs], L, S, max_px)


def warp_quad(img, quad, L, S, max_px=MAX_TEX_PX):
    """Image quad (corners for texture TL, TR, BR, BL) -> texture of about L x S aspect, longest side max_px."""
    import cv2

    k = max_px / max(L, S, 1e-9)
    tw, th = max(8, int(round(L * k))), max(8, int(round(S * k)))
    M = cv2.getPerspectiveTransform(np.float32(quad), np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]))
    return cv2.warpPerspective(img, M, (tw, th), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- spec -> textures
def _photo_path(spec):
    src = spec.get("source_image") or {}
    p = src.get("path")
    if not p:
        return None
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    return p if p.exists() else None


def _px(o, key):
    """box_px / point_px of a spec object (pixels in source_image), or the older source_px entry."""
    v = o.get(f"{key}_px")
    if v is None:
        v = (o.get("source_px") or {}).get(key)
    if v is None or not all(isinstance(t, (int, float)) for t in v):
        return None
    return [float(t) for t in v]


def _tex_dir(spec):
    sid = spec.get("session_id")
    if sid and all(c.isalnum() or c in "-_" for c in str(sid)):
        d = ROOT / "outputs" / str(sid) / "tex"
    else:
        d = Path(tempfile.gettempdir()) / "tidybot_tex"
    d.mkdir(parents=True, exist_ok=True)
    return d


def wants_texture(p):
    """Box-like objects get a photo top face; round cups, cans, and eyeglasses keep their look."""
    return p.get("kind") in TEXTURED_KINDS


def _key(*parts):
    return hashlib.sha1(repr((CACHE_VERSION,) + parts).encode()).hexdigest()[:16]


def build_textures(spec, layout):
    """-> {"objects": {body_name: png path}, "rgba": {body_name: side color}, "mat": {"texture", "x": (x0, x1), "y": (y0, y1)} | None, "warnings"}."""
    out = {"objects": {}, "rgba": {}, "mat": None, "warnings": []}
    photo = _photo_path(spec)
    if photo is None:
        if (spec.get("source_image") or {}).get("path"):
            out["warnings"].append("textures: source photo not found, plain colors")
        return out
    try:
        import cv2
        from PIL import Image

        img = np.asarray(Image.open(photo).convert("RGB"))
    except Exception as e:  # noqa: BLE001 - textures are cosmetic
        out["warnings"].append(f"textures: cannot read the photo ({type(e).__name__}), plain colors")
        return out
    Hi, Wi = img.shape[:2]
    src = spec.get("source_image") or {}
    sx = Wi / float(src.get("width") or Wi)  # the stored photo may be a resized copy of the one Gemma saw
    sy = Hi / float(src.get("height") or Hi)
    stamp = (str(photo), photo.stat().st_mtime_ns, Wi, Hi)
    tdir = _tex_dir(spec)

    corners = (spec.get("frame") or {}).get("desk_corners_px")
    H = Hinv = None
    if corners and len(corners) == 4:
        try:
            from .real2sim import table_homography

            H = table_homography([[c[0] * sx, c[1] * sy] for c in corners])
            Hinv = np.linalg.inv(H)
        except Exception:  # noqa: BLE001
            H = Hinv = None

    def to_ws(pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, H).reshape(-1, 2)

    def to_img(pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, Hinv).reshape(-1, 2)

    spec_objs = {o.get("body_name") or f"obj_{o.get('id')}": o for o in spec.get("objects", [])}
    boxes = {b: (_px(o, "box"), _px(o, "point")) for b, o in spec_objs.items()}
    boxes = {b: ([v * (sx if i % 2 == 0 else sy) for i, v in enumerate(bx)] if bx else None,
                 [pt[0] * sx, pt[1] * sy] if pt else None) for b, (bx, pt) in boxes.items()}
    holes, todo = [], []
    for p in layout["objects"]:
        b = p["body_name"]
        box, pt = boxes.get(b, (None, None))
        if box is None and pt is None:
            continue
        if box is None:
            r = 0.03 * max(Wi, Hi)
            box = [pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r]
        box = [max(0.0, box[0]), max(0.0, box[1]), min(Wi - 1.0, box[2]), min(Hi - 1.0, box[3])]
        others = [q[1] for k, q in boxes.items() if k != b and q[1] is not None]
        cnt = None
        try:
            cnt = segment(img, box, pt, others)
        except Exception:  # noqa: BLE001
            cnt = None
        if cnt is None:
            x0, y0, x1, y1 = box
            cnt = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        holes.append(cnt)
        if wants_texture(p):
            todo.append((p, cnt, box, pt))

    clean = None  # the photo with every object painted out: the mat, and the background of each object's crop
    try:
        clean = _inpaint(img, holes)
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(f"textures: inpainting failed ({type(e).__name__})")
    for p, cnt, box, pt in todo:
        b = p["body_name"]
        name = f"obj_{_key(stamp, box, pt, round(p['yaw'], 3), [round(v, 4) for v in p['dims'][:2]])}.png"
        path = tdir / name
        try:
            m0 = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m0, [np.int32(np.round(cnt))], 1)
            if m0.any():  # the box's sides take the object's mean photo color
                c = img[m0.astype(bool)].reshape(-1, 3).mean(0) / 255 * TEX_GAIN
                out["rgba"][b] = [round(float(v), 3) for v in c] + [1.0]
            if not path.exists():
                src_img = img
                if clean is not None:  # outside the object's own outline the crop shows the clean desk
                    m = np.zeros(img.shape[:2], np.uint8)
                    cv2.fillPoly(m, [np.int32(np.round(cnt))], 1)
                    m = cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(bool)
                    src_img = clean.copy()
                    src_img[m] = img[m]
                tex = _object_texture(src_img, cnt, p, to_ws if H is not None else None, to_img if H is not None else None)
                Image.fromarray(_gain(tex)).save(path)
            out["objects"][b] = str(path)
        except Exception as e:  # noqa: BLE001
            out["warnings"].append(f"textures: {p['name']}: {type(e).__name__}, plain color")

    if H is not None and clean is not None:
        try:
            mpath = tdir / f"mat_{_key(stamp, [tuple(c) for c in corners], WORKSPACE['x'], WORKSPACE['y'])}.png"
            if not mpath.exists():
                Image.fromarray(_gain(_desk_mat(clean, Hinv))).save(mpath)
            out["mat"] = {"texture": str(mpath), "x": tuple(WORKSPACE["x"]), "y": tuple(WORKSPACE["y"])}
        except Exception as e:  # noqa: BLE001
            out["warnings"].append(f"textures: desk mat failed ({type(e).__name__})")
    return out


def _object_texture(img, cnt, p, to_ws, to_img):
    """Top-face texture for plan p, aligned with the twin box (local +x along the plan's yaw).

    With the desk homography the object's contour is mapped to the table, measured in the box's own frame, and
    that rectangle's corners are mapped back into the photo: the crop is a rectified, top-down view whose axes
    match the box exactly (perspective and the photo -> workspace squeeze included). Without it: the ported
    minAreaRect crop."""
    import cv2

    if to_ws is None:
        c, L, S, e = _long_axis(cv2.minAreaRect(cnt.astype(np.float32)))
        return crop_texture(img, c, L, S, e)
    ws = to_ws(cnt)
    ctr = ws.mean(0)
    yaw = p["yaw"]
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-math.sin(yaw), math.cos(yaw)])
    d = ws - ctr
    a, b = d @ u, d @ v
    a0, a1, b0, b1 = a.min(), a.max(), b.min(), b.max()
    corners = [ctr + a0 * u + b1 * v, ctr + a1 * u + b1 * v, ctr + a1 * u + b0 * v, ctr + a0 * u + b0 * v]
    L, S = p["dims"][0], p["dims"][1]
    return warp_quad(img, to_img(corners), L, S)


def _inpaint(img, holes):
    """The photo with every object outline painted out (Telea inpainting at <= 1200 px), at full size."""
    import cv2

    Hi, Wi = img.shape[:2]
    k = min(1.0, 1200 / max(Wi, Hi))
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img.copy()
    hole = np.zeros(small.shape[:2], np.uint8)
    for cnt in holes:
        cv2.fillPoly(hole, [np.int32(np.round(cnt * k))], 1)
    hole = cv2.dilate(hole, np.ones((15, 15), np.uint8))
    clean = cv2.inpaint(small, hole, 9, cv2.INPAINT_TELEA)
    return cv2.resize(clean, (Wi, Hi), interpolation=cv2.INTER_LINEAR) if k < 1 else clean


def _desk_mat(clean, Hinv):
    """The inpainted photo rectified onto WORKSPACE: top = +y, right = +x."""
    import cv2

    (x0, x1), (y0, y1) = WORKSPACE["x"], WORKSPACE["y"]
    tw, th = int((x1 - x0) * MAT_PX_PER_M), int((y1 - y0) * MAT_PX_PER_M)
    ws_corners = np.float32([[x0, y1], [x1, y1], [x1, y0], [x0, y0]])
    img_corners = cv2.perspectiveTransform(ws_corners.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
    M = cv2.getPerspectiveTransform(np.float32(img_corners), np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]))
    return cv2.warpPerspective(clean, M, (tw, th), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def is_flat_bag(name):
    return any(w in str(name).lower() for w in BAG_WORDS)
