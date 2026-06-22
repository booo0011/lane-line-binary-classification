#!/usr/bin/env python3
"""Visual-quality check — overlay lane polygons on sample images.

Usage:
    python scripts/visualize_polygon.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from src.config import Config
from src.label_builder import compute_ego_label, get_polygon


def visualize_samples(data_root, n_samples=20, output_dir=None):
    """Randomly sample images, draw the lane polygon and ego-point,
    and save to disk for manual inspection."""
    if output_dir is None:
        output_dir = os.path.join(Config.OUTPUT_DIR, "viz")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_paths = list(Path(data_root).rglob("label_data*.json"))
    all_anns = []
    for jp in json_paths:
        with open(jp) as f:
            for line in f:
                all_anns.append(json.loads(line.strip()))

    rng = np.random.default_rng(Config.SEED)
    sampled = rng.choice(all_anns, min(n_samples, len(all_anns)),
                         replace=False)

    for i, ann in enumerate(sampled):
        img_path = Path(data_root) / ann["raw_file"]
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        h_samples = ann["h_samples"]
        lanes = ann["lanes"]
        label = compute_ego_label(h_samples, lanes)

        ego_x, ego_y = 640, max(h_samples)
        poly = get_polygon(h_samples, lanes, ego_x, ego_y)
        if poly is None:
            continue

        # Semi-transparent polygon fill
        overlay = image.copy()
        cv2.fillPoly(overlay, [poly.astype(np.int32)],
                      (0, 255, 0) if label == 1 else (0, 0, 255))
        image = cv2.addWeighted(overlay, 0.3, image, 0.7, 0)

        # Polygon outline
        cv2.polylines(image, [poly.astype(np.int32)], True,
                       (255, 255, 0), 2)

        # Ego-point
        color = (0, 255, 0) if label == 1 else (0, 0, 255)
        cv2.circle(image, (ego_x, ego_y), 8, color, -1)
        cv2.circle(image, (ego_x, ego_y), 10, (255, 255, 255), 1)

        # Label text
        label_text = "IN_LANE" if label == 1 else "OUT_OF_LANE"
        cv2.putText(image, label_text, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)

        out_path = output_dir / f"viz_{i:03d}_label{label}.jpg"
        cv2.imwrite(str(out_path), image)

    print(f"[OK] Visualisations saved to: {output_dir}")
    print("  Manually verify: polygon alignment, ego-point label correctness.")


if __name__ == "__main__":
    visualize_samples(Config.DATA_DIR)
