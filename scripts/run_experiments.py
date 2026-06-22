#!/usr/bin/env python3
"""One-click training — runs Balanced, Enhanced, and Final Enhanced experiments.

Usage:
    python scripts/run_experiments.py

Prerequisites:
    scripts/prepare_balanced.py     (-> output/balanced/train_balanced.csv, val_balanced.csv)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import Config
from src.utils import seed_everything
from src.dataset import BalancedTuSimpleDataset
from src.transforms import get_train_transform, get_val_transform, get_enhanced_transform
from src.train import run_training, build_weighted_sampler


def main():
    device = Config.DEVICE
    seed_everything(Config.SEED)

    # ── Paths ─────────────────────────────────────────────────────
    balanced_csv = os.path.join(Config.OUTPUT_DIR, "train_balanced.csv")
    val_balanced_csv = os.path.join(Config.OUTPUT_DIR, "val_balanced.csv")

    for path, name in [(balanced_csv, "train"), (val_balanced_csv, "val")]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name} CSV not found at {path}. "
                f"Run scripts/prepare_balanced.py first.")

    import pandas as pd
    val_df = pd.read_csv(val_balanced_csv)
    # Build mask: True where aug_type == 'real' AND label == 0
    val_real_mask = (
        (val_df["aug_type"] == "real") & (val_df["label"] == 0)
    ).values
    print(f"Val real negatives (reference): {val_real_mask.sum()}")

    # ── Experiment 1: Enhanced (balanced train + original val) ────
    print("\n" + "=" * 60)
    print("  EXPERIMENT 1/3: ENHANCED")
    print("=" * 60)

    train_ds_balanced = BalancedTuSimpleDataset(
        balanced_csv, transform=get_train_transform(Config.IMG_SIZE))
    val_ds_original = BalancedTuSimpleDataset(
        val_balanced_csv, transform=get_val_transform(Config.IMG_SIZE))

    sampler1 = build_weighted_sampler(train_ds_balanced)
    train_loader1 = DataLoader(
        train_ds_balanced, batch_size=Config.BATCH_SIZE,
        sampler=sampler1, num_workers=2, pin_memory=True)
    val_loader1 = DataLoader(
        val_ds_original, batch_size=Config.BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=True)

    enhanced_results = run_training(
        train_loader1, val_loader1, mode="enhanced", log_subdir="enhanced",
        val_real_mask=val_real_mask)

    torch.cuda.empty_cache()

    # ── Experiment 2: Final (balanced train + balanced val) ──────
    print("\n" + "=" * 60)
    print("  EXPERIMENT 2/3: FINAL")
    print("=" * 60)

    model_final_path = enhanced_results["best_model_path"]
    val_loader_balanced = DataLoader(
        val_ds_original, batch_size=Config.BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=True)

    # Reuse the same setup but use the val_balanced as val
    final_results = run_training(
        train_loader1, val_loader_balanced, mode="enhanced",
        log_subdir="final",
        val_real_mask=val_real_mask)

    torch.cuda.empty_cache()

    # ── Experiment 3: Final Enhanced (stronger augmentations) ────
    print("\n" + "=" * 60)
    print("  EXPERIMENT 3/3: FINAL ENHANCED")
    print("=" * 60)

    train_ds_fe = BalancedTuSimpleDataset(
        balanced_csv, transform=get_enhanced_transform(Config.IMG_SIZE))

    sampler_fe = build_weighted_sampler(train_ds_fe)
    train_loader_fe = DataLoader(
        train_ds_fe, batch_size=Config.BATCH_SIZE,
        sampler=sampler_fe, num_workers=2, pin_memory=True)

    fe_results = run_training(
        train_loader_fe, val_loader_balanced, mode="final_enhanced",
        log_subdir="final_enhanced",
        val_real_mask=val_real_mask)

    torch.cuda.empty_cache()

    # ── Summary ───────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  ALL EXPERIMENTS COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Enhanced        best val_f1_0: {enhanced_results['best_f1_0']:.4f}")
    print(f"  Final           best val_f1_0: {final_results['best_f1_0']:.4f}")
    print(f"  Final Enhanced  best val_f1_0: {fe_results['best_f1_0']:.4f}")
    print(f"\n  Checkpoints:")
    for r in [enhanced_results, final_results, fe_results]:
        print(f"    {r['best_model_path']}")
    print(f"  TensorBoard: tensorboard --logdir {Config.OUTPUT_DIR}/runs")


if __name__ == "__main__":
    main()
