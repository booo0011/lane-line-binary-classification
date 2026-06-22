"""Ego-point label construction.

Converts TuSimple sparse-lane annotations into a binary IN_LANE(1)/OUT_OF_LANE(0) label
by finding the closest left/right lanes to the image centre, linearly extrapolating them
to ego_y, building a closed polygon, and testing whether the ego-point falls inside it.
"""

import cv2
import numpy as np


def compute_ego_label(h_samples, lanes, img_width=1280):
    """Return 1 (IN_LANE) or 0 (OUT_OF_LANE) for a single TuSimple annotation.

    Steps:
    1. Find the left/right lanes closest to ego_x at the bottom.
    2. Linearly extrapolate each lane down to ego_y (bottom of h_samples).
    3. Build a closed polygon from the two lane point sets.
    4. Test the ego-point via cv2.pointPolygonTest.
    """
    ego_x = img_width // 2
    ego_y = max(h_samples)

    # ── Find closest left / right lanes to ego_x ──────────────────
    left_lane = []
    right_lane = []
    min_left_dist = float("inf")
    min_right_dist = float("inf")

    for lane in lanes:
        pts = [(x, y) for x, y in zip(lane, h_samples) if x > 0]
        if not pts:
            continue

        bottom_x = pts[-1][0]       # x of the lowest valid lane point
        if bottom_x < ego_x:
            if (ego_x - bottom_x) < min_left_dist:
                min_left_dist = ego_x - bottom_x
                left_lane = pts
        else:
            if (bottom_x - ego_x) < min_right_dist:
                min_right_dist = bottom_x - ego_x
                right_lane = pts

    if len(left_lane) < 2 or len(right_lane) < 2:
        return 0                    # OUT_OF_LANE — insufficient boundary

    # ── Extrapolate lane down to ego_y ────────────────────────────
    def extend_to_bottom(pts, target_y):
        if pts[-1][1] < target_y:
            x1, y1 = pts[-2]
            x2, y2 = pts[-1]
            if y2 != y1:            # guard against vertical slope
                ext_x = int(x2 + (target_y - y2) * (x2 - x1) / (y2 - y1))
                pts.append((ext_x, target_y))
        return pts

    left_lane = extend_to_bottom(left_lane, ego_y)
    right_lane = extend_to_bottom(right_lane, ego_y)

    # ── Build closed polygon: left lane top→bottom + right lane bottom→top
    polygon = np.array(left_lane + right_lane[::-1], dtype=np.int32)

    dist = cv2.pointPolygonTest(polygon, (ego_x, ego_y), measureDist=False)
    return 1 if dist >= 0 else 0


def get_polygon(h_samples, lanes, ego_x, ego_y):
    """Build the lane polygon for the closest left/right lanes.

    Returns a numpy array of polygon vertices, or None if insufficient lane data.
    """
    left_lane, right_lane = [], []
    min_left_dist, min_right_dist = float("inf"), float("inf")

    for lane in lanes:
        pts = [(x, y) for x, y in zip(lane, h_samples) if x > 0]
        if not pts:
            continue
        bottom_x = pts[-1][0]
        if bottom_x < ego_x:
            if (ego_x - bottom_x) < min_left_dist:
                min_left_dist = ego_x - bottom_x
                left_lane = pts.copy()
        else:
            if (bottom_x - ego_x) < min_right_dist:
                min_right_dist = bottom_x - ego_x
                right_lane = pts.copy()

    if len(left_lane) < 4 or len(right_lane) < 4:
        return None

    def extend(pts, target_y):
        if pts[-1][1] < target_y:
            x1, y1 = pts[-2]
            x2, y2 = pts[-1]
            if y2 != y1:
                pts.append((int(x2 + (target_y - y2) * (x2 - x1) / (y2 - y1)), target_y))
        return pts

    left_lane = extend(left_lane, ego_y)
    right_lane = extend(right_lane, ego_y)
    return np.array(left_lane + right_lane[::-1], dtype=np.int32)
