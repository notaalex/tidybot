"""Pixel <-> world conversion and drawing helpers.

MuJoCo cameras look down their local -z axis, with x to the right and y up.
`depth` is the planar depth image (meters) from mujoco.Renderer with depth rendering on.
Image row 0 is the top of the image; points are (u, v) = (column, row).
"""
import numpy as np
from PIL import Image, ImageDraw


def _focal_px(model, cid, H):
    fovy = np.deg2rad(model.cam_fovy[cid])
    return (H / 2) / np.tan(fovy / 2)


def pixel_to_world(u, v, depth, model, data, cam="overhead", W=640, H=480):
    """Back-project pixel (u, v) to a 3D world point using the depth image."""
    cid = model.camera(cam).id
    f = _focal_px(model, cid, H)
    u = int(np.clip(round(u), 0, W - 1))
    v = int(np.clip(round(v), 0, H - 1))
    z = float(depth[v, u])
    p_cam = np.array([(u - W / 2) * z / f, -(v - H / 2) * z / f, -z])
    return data.cam_xpos[cid] + data.cam_xmat[cid].reshape(3, 3) @ p_cam


def world_to_pixel(p_world, model, data, cam="overhead", W=640, H=480):
    """Project a 3D world point to pixel (u, v). Inverse of pixel_to_world."""
    cid = model.camera(cam).id
    f = _focal_px(model, cid, H)
    R = data.cam_xmat[cid].reshape(3, 3)
    p_cam = R.T @ (np.asarray(p_world) - data.cam_xpos[cid])
    z = -p_cam[2]
    return (W / 2 + f * p_cam[0] / z, H / 2 - f * p_cam[1] / z)


def draw_points(img, points, labels=None, color=(255, 40, 40)):
    """Return a copy of `img` (np.ndarray or PIL) with numbered/labeled points drawn."""
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img.copy()
    d = ImageDraw.Draw(im)
    for i, (x, y) in enumerate(points):
        r = 6
        d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=3)
        text = labels[i] if labels else str(i)
        d.text((x + r + 2, y - r), text, fill=color)
    return im
