#!/usr/bin/env python3
"""Balanced-dataset construction entry-point.

Usage:
    python scripts/prepare_balanced.py

Prerequisites:
    Dataset files (label_data*.json) must be available under Config.DATA_DIR.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.utils import seed_everything
from src.balance_builder import build_balanced_dataset, build_balanced_val_set


def main():
    data_root = Config.DATA_DIR

    print("=" * 60)
    print("  Balanced Dataset Construction (Horizontal Translation)")
    print("=" * 60)

    seed_everything(Config.SEED)

    # ── 1. Load & group annotations by clip ──────────────────────
    json_paths = list(Path(data_root).rglob("label_data*.json"))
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

    # ── 2. Clip-level 80/20 split (matches notebook — uses np.random.shuffle) ──
    import numpy as np
    np.random.seed(Config.SEED)

    all_clips = sorted(clip_dict.keys())
    np.random.shuffle(all_clips)
    split_idx = int(0.8 * len(all_clips))
    train_clips = set(all_clips[:split_idx])
    val_clips = set(all_clips[split_idx:])

    train_original = []
    val_original = []
    for cid, samples in clip_dict.items():
        if cid in train_clips:
            train_original.extend(samples)
        else:
            val_original.extend(samples)

    print(f"Training clips: {len(train_clips)}, samples: {len(train_original)}")
    print(f"Val clips: {len(val_clips)}, samples: {len(val_original)}")

    # ── 3. Build balanced training set ──────────────────────────
    # build_balanced_dataset reads from disk independently and does
    # its own clip-level split (same seed → identical result).
    balanced_csv = build_balanced_dataset(data_root, warp_fraction=0.3)

    # ── 4. Build balanced validation set ──────────────────────
    val_csv = build_balanced_val_set(data_root, val_original)

    print(f"\nDone.")
    print(f"  Train balanced CSV: {balanced_csv}")
    print(f"  Val balanced CSV:   {val_csv}")


if __name__ == "__main__":
    main()
