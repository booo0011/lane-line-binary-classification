"""PyTorch datasets for lane binary classification.

Two dataset classes mirror the notebook exactly:
  - TuSimpleDataset: raw TuSimple data with clip-based train/val split
  - BalancedTuSimpleDataset: balanced CSV-based dataset (for training and validation)
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import Config
from .label_builder import compute_ego_label
from .transforms import get_train_transform, get_val_transform


class TuSimpleDataset(Dataset):
    """Raw TuSimple dataset with clip-based train/val split.

    Recursively locates label_data*.json files, groups samples by clip ID,
    splits clips 80/20, and applies the appropriate transform pipeline.
    """

    def __init__(self, data_dir, is_train=True):
        self.data_dir = data_dir
        self.is_train = is_train
        self.samples = []           # list of (img_path, label)

        json_paths = list(Path(data_dir).rglob("label_data*.json"))
        print(f"Found {len(json_paths)} label files.")

        # Group samples by clip ID for clip-level splitting
        clip_dict = defaultdict(list)

        for json_path in json_paths:
            base_dir = json_path.parent
            with open(json_path, "r") as f:
                for line in f:
                    ann = json.loads(line)
                    img_path = os.path.join(base_dir, ann["raw_file"])
                    if os.path.exists(img_path):
                        label = compute_ego_label(
                            ann["h_samples"], ann["lanes"])
                        clip_id = os.path.dirname(ann["raw_file"])
                        clip_dict[clip_id].append((img_path, label))

        # Clip-level 80/20 split (same seed as notebook)
        all_clips = sorted(clip_dict.keys())
        np.random.seed(Config.SEED)
        np.random.shuffle(all_clips)

        split_idx = int(0.8 * len(all_clips))
        train_clips = set(all_clips[:split_idx])
        val_clips = set(all_clips[split_idx:])

        target_clips = train_clips if is_train else val_clips

        for clip in target_clips:
            self.samples.extend(clip_dict[clip])

        print(f"Mode: {'Train' if is_train else 'Val'} | "
              f"Clips: {len(target_clips)} | Samples: {len(self.samples)}")

        # Data augmentation pipeline per the notebook
        if is_train:
            self.transform = get_train_transform(Config.IMG_SIZE)
        else:
            self.transform = get_val_transform(Config.IMG_SIZE)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Crop valid ROI [160:710] as defined in the notebook
        roi = img[160:710, :]
        img_tensor = self.transform(roi)
        return img_tensor, torch.tensor(label, dtype=torch.float32)


class BalancedTuSimpleDataset(Dataset):
    """Balanced dataset loaded from a CSV file.

    The CSV is produced by balance_builder and contains columns:
        img_path, label, is_aug, dx
    """

    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        print(f"Loaded {len(self.df)} samples from balanced CSV.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(row["img_path"])
        if img is None:
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Crop valid ROI [160:710]
        roi = img[160:710, :]
        if self.transform:
            roi = self.transform(roi)
        return roi, torch.tensor(row["label"], dtype=torch.float32)
