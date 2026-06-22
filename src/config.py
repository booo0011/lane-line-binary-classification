"""Configuration for the lane binary classification project.

All parameters match the final training notebook (train.ipynb) exactly.
"""

import os
import torch


class Config:
    # ── Project paths ────────────────────────────────────────────
    # Override DATA_DIR to point to your local TuSimple dataset root
    DATA_DIR = os.environ.get("DATA_DIR", "data/tusimple")
    OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./output")

    # ── Random seed ──────────────────────────────────────────────
    SEED = 42

    # ── Device ───────────────────────────────────────────────────
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Model / input ────────────────────────────────────────────
    IMG_SIZE = (224, 224)
    NUM_CLASSES = 2

    # ── Training hyperparameters ─────────────────────────────────
    BATCH_SIZE = 32
    EPOCHS = 10
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    PATIENCE = 3           # early stopping patience

    # ── Focal Loss ───────────────────────────────────────────────
    FL_ALPHA = 0.5
    FL_GAMMA = 2.0


# Ensure output directory exists
os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
