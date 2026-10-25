"""Real photo -> object list for scene.build_model (milestone M7).

The 4 desk corners in the photo (from Gemma, or the image frame as a fallback; order: top-left,
top-right, bottom-right, bottom-left, as seen in the photo) define a homography that maps any
photo pixel onto the robot's reachable workspace on the sim table (scene.WORKSPACE).
"""
import cv2
import numpy as np

from .scene import WORKSPACE


def table_homography(corners_px, rect=WORKSPACE):
    """3x3 matrix mapping photo pixels -> sim table (x, y) in meters, inside `rect`.

    Photo top-left corner -> (x_min, y_max), matching the overhead camera (image up = +y).
    """
    (x0, x1), (y0, y1) = rect["x"], rect["y"]
    src = np.asarray(corners_px, dtype=np.float32)
    dst = np.array([[x0, y1], [x1, y1], [x1, y0], [x0, y0]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def map_points(H, points_px):
    """Apply homography H to a list of (x, y) pixel points -> array of (x, y) table coords."""
    pts = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def photo_to_objects(photo, corners_px, brain, margin=0.03, min_gap=0.06):
    """-> (objects, debug_image). See PROJECT_BRIEF.md section 7.1b.

    TODO (M7):
      1. det = brain.perceive_photo(photo)
      2. H = table_homography(corners_px); xy = map_points(H, [o["point"] for o in det["objects"]])
      3. yaw for pens from mapped endpoints: atan2(dy, dx)
      4. clamp to table minus margin; push apart objects closer than min_gap; drop ones inside cup/bin
      5. color_hex -> rgba; shape -> scene shape table
      6. debug image: photo with corners, points, labels (vision.draw_points)
    """
    raise NotImplementedError
