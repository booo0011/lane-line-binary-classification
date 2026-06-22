"""Balanced dataset construction via horizontal translation + mirror fill.

Strategy (matches notebook exactly):
  - Shift the lane polygon by dx, test if ego-point exits → if OUT_OF_LANE, shift image
  - BORDER_REFLECT_101 mirror fill for natural edge handling
  - Shifts from -350 to 350 px (40 steps), filter out |dx| < 60
  - Up to 2 augmented negatives per source image
  - Target ratio IN_LANE : OUT_OF_LANE = 2 : 1
  - Full-size images stored (ROI crop occurs at Dataset level)
"""

import os
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import Config
from .label_builder import get_polygon


def generate_perspective_neg(img, polygon, ego_x, ego_y, warp_range=(20, 80)):
    """Generate a perspective-warped OUT_OF_LANE negative via keystoning.

    Shifts the top-left and top-right corners in opposite directions by a
    random dx, holding bottom corners fixed.  This creates a trapezoidal
    distortion that simulates road taper — visually distinct from the rigid
    horizontal shift augmentation.

    Parameters
    ----------
    img : np.ndarray (H, W, 3)
        Source image.
    polygon : np.ndarray (N, 2)
        Lane polygon vertices (integer coordinates).
    ego_x, ego_y : int
        Ego-point coordinates in the original image.
    warp_range : tuple (min, max)
        Range (px) for the corner offset |dx|.

    Returns
    -------
    (np.ndarray, dict) or None — (warped_img, meta_dict) if OUT_OF_LANE,
    or None if the warp did not produce a valid negative.
    """
    h, w = img.shape[:2]

    # Sample a random signed offset
    dx = np.random.randint(warp_range[0], warp_range[1] + 1)
    if np.random.random() < 0.5:
        dx = -dx

    # Keystoning: top corners shift in opposite directions, bottom fixed
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([[dx, 0], [w - dx, 0], [w, h], [0, h]])

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # Transform the polygon vertices by the same homography
    ones = np.ones((polygon.shape[0], 1), dtype=np.float32)
    poly_hom = np.hstack([polygon.astype(np.float32), ones])
    transformed = (M @ poly_hom.T).T
    transformed[:, 0] /= transformed[:, 2]
    transformed[:, 1] /= transformed[:, 2]
    warped_poly = transformed[:, :2].astype(np.int32)

    # The ego-point stays fixed (camera origin doesn't move),
    # test it against the warped polygon
    dist = cv2.pointPolygonTest(warped_poly, (ego_x, ego_y), measureDist=False)

    if dist >= 0:
        return None  # still IN_LANE — not a usable negative

    if cv2.contourArea(warped_poly.reshape(-1, 1, 2)) < 200:
        return None

    return warped, {"dx": dx, "aug_type": "perspective"}


def build_balanced_dataset(data_dir, output_dir=None, warp_fraction=0.3):
    """Build a balanced training dataset.

    Steps:
    1. Read all TuSimple annotations and group by clip.
    2. Perform the same 80/20 clip split used by TuSimpleDataset.
    3. Compute labels and the lane polygon for each training sample.
    4. Generate augmented OUT_OF_LANE samples via horizontal translation
       and perspective warp.
    5. Save the final balanced CSV.

    Parameters
    ----------
    data_dir : str
        Root directory containing label_data*.json files.
    output_dir : str or None
        Output directory for augmented images and CSV.  Defaults to
        Config.OUTPUT_DIR / 'balanced'.
    warp_fraction : float
        Fraction of augmented negatives that use perspective warp
        instead of horizontal shift (default 0.3).

    Returns
    -------
    str — path to train_balanced.csv.
    """
    output_dir = Config.OUTPUT_DIR if output_dir is None else output_dir
    aug_dir = os.path.join(output_dir, "aug_images")
    os.makedirs(aug_dir, exist_ok=True)

    # Fix seeds for reproducibility (matching notebook)
    np.random.seed(Config.SEED)
    random.seed(Config.SEED)

    # ── Step 1: load & group annotations by clip ──────────────────
    import json
    json_paths = list(Path(data_dir).rglob("label_data*.json"))
    clip_dict = defaultdict(list)

    for json_path in json_paths:
        base_dir = json_path.parent
        with open(json_path, "r") as f:
            for line in f:
                ann = json.loads(line)
                img_path = os.path.join(base_dir, ann["raw_file"])
                if os.path.exists(img_path):
                    clip_id = os.path.dirname(ann["raw_file"])
                    clip_dict[clip_id].append((img_path, ann))

    # ── Step 2: clip-level 80/20 split ────────────────────────────
    all_clips = sorted(clip_dict.keys())
    np.random.shuffle(all_clips)
    split_idx = int(0.8 * len(all_clips))
    train_clips = set(all_clips[:split_idx])

    train_original_samples = []
    for clip in train_clips:
        train_original_samples.extend(clip_dict[clip])

    print(f"[*] Found original training samples: {len(train_original_samples)}")

    # ── Step 3: compute labels & build records ────────────────────
    shifts = np.linspace(-350, 350, 40, dtype=int)

    balanced_data = []
    out_of_lane_count = 0
    in_lane_count = 0

    for img_path, ann in train_original_samples:
        ego_x, ego_y = 640, max(ann["h_samples"])
        poly = get_polygon(ann["h_samples"], ann["lanes"], ego_x, ego_y)
        label = 0
        if poly is not None:
            dist = cv2.pointPolygonTest(poly, (ego_x, ego_y), measureDist=False)
            label = 1 if dist >= 0 else 0

        balanced_data.append({
            "img_path": img_path, "label": label,
            "is_aug": False, "dx": 0, "aug_type": "real",
        })
        if label == 1:
            in_lane_count += 1
        else:
            out_of_lane_count += 1

    # ── Step 4: target ratio 2:1 ──────────────────────────────────
    target_out_of_lane = in_lane_count // 2
    needed_aug = target_out_of_lane - out_of_lane_count

    print(f"[*] Initial distribution: IN_LANE={in_lane_count}, "
          f"OUT_OF_LANE={out_of_lane_count}")
    print(f"[*] Need augmented OOL samples: {max(0, needed_aug)} "
          f"(target ratio 2:1)")

    if needed_aug > 0:
        aug_candidates = train_original_samples.copy()
        random.shuffle(aug_candidates)

        for img_path, ann in aug_candidates:
            if needed_aug <= 0:
                break

            ego_x, ego_y = 640, max(ann["h_samples"])
            poly = get_polygon(ann["h_samples"], ann["lanes"], ego_x, ego_y)
            if poly is None:
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]

            aug_count_for_this_img = 0

            for _ in range(2):  # at most 2 attempts per source image
                if needed_aug <= 0 or aug_count_for_this_img >= 2:
                    break

                use_warp = np.random.random() < warp_fraction
                aug_path = None
                aug_meta = {}

                if use_warp:
                    # Perspective warp path
                    result = generate_perspective_neg(
                        img, poly, ego_x, ego_y, warp_range=(10, 150))
                    if result is not None:
                        warped_img, meta = result
                        aug_name = f"aug_warp_{meta['dx']}_{os.path.basename(img_path)}"
                        aug_path = os.path.join(aug_dir, aug_name)
                        cv2.imwrite(aug_path, warped_img)
                        aug_meta = {"aug_type": "perspective", "dx": int(meta["dx"])}
                else:
                    # Horizontal shift path — try shuffled shifts, pick first valid
                    np.random.shuffle(shifts)
                    for dx in shifts:
                        if abs(dx) < 60:
                            continue

                        shifted_poly = poly.copy()
                        shifted_poly[:, 0] += dx

                        dist = cv2.pointPolygonTest(
                            shifted_poly, (ego_x, ego_y), measureDist=False)
                        if dist < 0:
                            if cv2.contourArea(shifted_poly) < 200:
                                continue

                            M = np.float32([[1, 0, dx], [0, 1, 0]])
                            img_aug = cv2.warpAffine(
                                img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

                            aug_name = f"aug_shift_{dx}_{os.path.basename(img_path)}"
                            aug_path = os.path.join(aug_dir, aug_name)
                            cv2.imwrite(aug_path, img_aug)
                            aug_meta = {"aug_type": "shift", "dx": int(dx)}
                            break

                if aug_path is not None:
                    balanced_data.append({
                        "img_path": aug_path, "label": 0,
                        "is_aug": True, "dx": aug_meta.get("dx", 0),
                        "aug_type": aug_meta.get("aug_type", "shift"),
                    })
                    out_of_lane_count += 1
                    needed_aug -= 1
                    aug_count_for_this_img += 1

    # ── Step 5: write CSV (matches notebook path) ─────────────────
    df = pd.DataFrame(balanced_data)
    csv_path = os.path.join(output_dir, "train_balanced.csv")
    df.to_csv(csv_path, index=False)

    print(f"\n[OK] Balanced dataset saved to: {csv_path}")
    print(f"[*] Final: IN_LANE (1): {in_lane_count}, "
          f"OUT_OF_LANE (0): {out_of_lane_count}")
    print(f"[*] Final ratio: 1 : {out_of_lane_count/in_lane_count:.2f}")

    return csv_path


def build_balanced_val_set(data_dir, val_original_samples, output_dir=None,
                           target_val_out=180):
    """Build a balanced validation set with ~180 augmented negative samples.

    Parameters
    ----------
    data_dir : str
        Root directory containing label_data*.json files.
    val_original_samples : list of (img_path, annotation)
        Original validation split samples.
    output_dir : str or None
    target_val_out : int
        Target number of OUT_OF_LANE samples (default 180 per notebook).

    Returns
    -------
    str — path to val_balanced.csv.
    """
    if output_dir is None:
        output_dir = Config.OUTPUT_DIR

    os.makedirs(output_dir, exist_ok=True)
    val_aug_dir = os.path.join(output_dir, "val_aug_images")
    os.makedirs(val_aug_dir, exist_ok=True)

    np.random.seed(Config.SEED)
    random.seed(Config.SEED)

    shifts = np.linspace(-350, 350, 40, dtype=int)

    val_balanced_data = []
    val_out_of_lane_count = 0
    val_in_lane_count = 0

    # Process original validation samples
    for img_path, ann in val_original_samples:
        ego_x, ego_y = 640, max(ann["h_samples"])
        poly = get_polygon(ann["h_samples"], ann["lanes"], ego_x, ego_y)
        label = 0
        if poly is not None:
            dist = cv2.pointPolygonTest(poly, (ego_x, ego_y), measureDist=False)
            label = 1 if dist >= 0 else 0

        val_balanced_data.append({
            "img_path": img_path, "label": label, "is_aug": False,
            "aug_type": "real",
        })
        if label == 1:
            val_in_lane_count += 1
        else:
            val_out_of_lane_count += 1

    # Supplement negatives to approximately target_val_out
    needed_val_aug = max(0, target_val_out - val_out_of_lane_count)

    if needed_val_aug > 0:
        val_aug_candidates = val_original_samples.copy()
        random.shuffle(val_aug_candidates)

        for img_path, ann in val_aug_candidates:
            if needed_val_aug <= 0:
                break

            ego_x, ego_y = 640, max(ann["h_samples"])
            poly = get_polygon(ann["h_samples"], ann["lanes"], ego_x, ego_y)
            if poly is None:
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue

            # At most 1 augmented sample per source image for val
            result = generate_perspective_neg(
                img, poly, ego_x, ego_y, warp_range=(20, 80))
            if result is None:
                continue

            warped_img, meta = result
            aug_name = f"val_warp_{meta['dx']}_{os.path.basename(img_path)}"
            aug_path = os.path.join(val_aug_dir, aug_name)
            cv2.imwrite(aug_path, warped_img)

            val_balanced_data.append({
                "img_path": aug_path, "label": 0, "is_aug": True,
                "aug_type": "perspective",
            })
            val_out_of_lane_count += 1
            needed_val_aug -= 1

    # Write CSV
    val_df = pd.DataFrame(val_balanced_data)
    val_csv_path = os.path.join(Config.OUTPUT_DIR, "val_balanced.csv")
    val_df.to_csv(val_csv_path, index=False)

    print(f"\n[OK] Balanced val set saved to: {val_csv_path}")
    print(f"[*] Enhanced val set — IN_LANE: {val_in_lane_count}, "
          f"OUT_OF_LANE: {val_out_of_lane_count}")

    return val_csv_path
