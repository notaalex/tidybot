"""Real photo -> object list for scene.build_model (milestone M7).

The user clicks the 4 desk corners in the photo (order: top-left, top-right, bottom-right,
bottom-left, as seen in the photo). A homography maps any photo pixel onto the sim table.
"""
import cv2
import numpy as np

TABLE_HALF = (0.6, 0.4)  # sim table half-extents in x, y (meters); matches assets/desk.xml


def table_homography(corners_px, half=TABLE_HALF):
    """3x3 matrix mapping photo pixels -> sim table (x, y) in meters.

    Photo top-left corner -> table (-x, +y), matching the overhead camera (image up = +y).
    """
    hx, hy = half
    src = np.asarray(corners_px, dtype=np.float32)
    dst = np.array([[-hx, hy], [hx, hy], [hx, -hy], [-hx, -hy]], dtype=np.float32)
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
