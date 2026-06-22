#!/usr/bin/env python3
"""Dataset splitting — clip-level grouping for train/val/test split.

Usage:
    python scripts/split_dataset.py

Outputs:
    data/split/train.csv   — training split
    data/split/val.csv     — validation split
    data/split/test.csv    — test split (from test_label.json if available)
"""

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.utils import seed_everything
from src.label_builder import compute_ego_label


def extract_clip_id(raw_file: str) -> str:
    """Extract clip identifier from raw_file path.

    Example: 'clips/0313-1/6040/20.jpg' -> '0313-1/6040'
    """
    parts = Path(raw_file).parts
    return "/".join(parts[1:3])


def precompute_labels(samples):
    """Pre-compute ego-point labels for all samples, discarding unusable ones."""
    labeled = []
    fail_count = 0
    print(f"Precomputing labels for {len(samples)} samples ...")
    for i, ann in enumerate(samples):
        if i % 500 == 0:
            print(f"  {i}/{len(samples)}")
        label = compute_ego_label(ann["h_samples"], ann["lanes"])
        ann["_label"] = label
        ann["_clip"] = extract_clip_id(ann["raw_file"])
        labeled.append(ann)
    print(f"[OK] Valid: {len(labeled)}  |  Failed: {fail_count}")
    return labeled


def split_by_clip(labeled_samples, train_ratio=0.80):
    """Split by clip — 80% train, 20% val (matches notebook)."""
    seed_everything(Config.SEED)

    clip_groups = defaultdict(list)
    for ann in labeled_samples:
        clip_groups[ann["_clip"]].append(ann)

    clip_list = list(clip_groups.items())
    import random
    random.shuffle(clip_list)

    split_idx = int(train_ratio * len(clip_list))
    train_clips = {cid for cid, _ in clip_list[:split_idx]}
    val_clips = {cid for cid, _ in clip_list[split_idx:]}

    train_samples = []
    val_samples = []
    for cid, anns in clip_list:
        if cid in train_clips:
            train_samples.extend(anns)
        else:
            val_samples.extend(anns)

    train_pos = sum(1 for a in train_samples if a["_label"] == 1)
    train_neg = sum(1 for a in train_samples if a["_label"] == 0)
    val_pos = sum(1 for a in val_samples if a["_label"] == 1)
    val_neg = sum(1 for a in val_samples if a["_label"] == 0)

    print(f"\nSplit complete (clip-level):")
    print(f"  Train: {len(train_samples)} samples "
          f"({len(train_clips)} clips)  "
          f"IN_LANE={train_pos}  OUT_OF_LANE={train_neg}")
    print(f"  Val:   {len(val_samples)} samples "
          f"({len(val_clips)} clips)  "
          f"IN_LANE={val_pos}  OUT_OF_LANE={val_neg}")
    return train_samples, val_samples


def save_csv(samples, csv_path):
    """Save split as a minimal CSV: img_path, label."""
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["img_path", "label"])
        for ann in samples:
            writer.writerow([ann["raw_file"], ann["_label"]])


def main():
    data_root = Config.DATA_DIR
    split_dir = os.path.join(data_root, "split")
    os.makedirs(split_dir, exist_ok=True)

    print("=" * 60)
    print("  Dataset Split (clip-level grouping)")
    print("=" * 60)

    # ── 1. Read training JSON files ───────────────────────────────
    json_paths = list(Path(data_root).rglob("label_data*.json"))
    if not json_paths:
        raise FileNotFoundError(
            f"No label_data*.json files found in {data_root}")

    all_train = []
    for jp in json_paths:
        with open(jp) as f:
            for line in f:
                all_train.append(json.loads(line.strip()))

    print(f"Training JSON samples: {len(all_train)}")

    # ── 2. Precompute labels ──────────────────────────────────────
    labeled_train = precompute_labels(all_train)

    # ── 3. Split by clip ─────────────────────────────────────────
    train_samples, val_samples = split_by_clip(labeled_train)

    # ── 4. Save ──────────────────────────────────────────────────
    save_csv(train_samples, os.path.join(split_dir, "train.csv"))
    save_csv(val_samples, os.path.join(split_dir, "val.csv"))
    print(f"\n[OK] Train/val CSVs saved to {split_dir}/")

    print("\nDone.")
    return train_samples, val_samples


if __name__ == "__main__":
    main()
