#!/usr/bin/env python3
"""Post-training evaluation using existing checkpoints."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.config import Config
from src.dataset import BalancedTuSimpleDataset
from src.transforms import get_val_transform
from src.model import LaneClassifier
from src.evaluate import evaluate_model, compute_metrics, print_classification_report


def load_model(ckpt_path, device):
    """Load a trained LaneClassifier checkpoint."""
    model = LaneClassifier().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return model


def main():
    device = Config.DEVICE
    output_dir = Config.OUTPUT_DIR

    # Try to load val_balanced.csv
    val_csv = os.path.join(output_dir, "val_balanced.csv")
    if not os.path.exists(val_csv):
        print(f"[ERROR] Val CSV not found: {val_csv}")
        print("  Run scripts/prepare_balanced.py first.")
        return

    val_ds = BalancedTuSimpleDataset(val_csv, transform=get_val_transform())
    val_loader = DataLoader(
        val_ds, batch_size=Config.BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True)
    print(f"Val set: {len(val_ds)} samples")

    val_df = pd.read_csv(val_csv)
    real_idx = val_df[val_df["aug_type"] == "real"].index.tolist()
    perspective_idx = val_df[val_df["aug_type"] == "perspective"].index.tolist()

    # Evaluate each checkpoint
    checkpoints = [
        ("best_model_enhanced.pth", "Enhanced"),
        ("best_model_final.pth", "Final"),
        ("best_model_final_enhanced.pth", "Final Enhanced"),
    ]

    for ckpt_name, label in checkpoints:
        ckpt_path = os.path.join(output_dir, ckpt_name)
        if not os.path.exists(ckpt_path):
            print(f"\n[SKIP] {label}: {ckpt_name} not found")
            continue

        print(f"\n{'=' * 55}")
        print(f"  Evaluating: {label} ({ckpt_name})")
        print(f"{'=' * 55}")

        model = load_model(ckpt_path, device)
        labels, preds, probs = evaluate_model(model, val_loader, device)
        metrics = print_classification_report(labels, preds, probs)

        # ── Disaggregated reference metrics ─────────────────────
        real_neg_labels = labels[real_idx]
        real_neg_preds = preds[real_idx]
        real_out_mask = real_neg_labels == 0

        if real_out_mask.sum() > 0:
            real_neg_acc = accuracy_score(
                real_neg_labels[real_out_mask],
                real_neg_preds[real_out_mask],
            )
        else:
            real_neg_acc = float("nan")

        warp_labels = labels[perspective_idx]
        warp_preds = preds[perspective_idx]
        warp_acc = accuracy_score(warp_labels, warp_preds) \
            if len(perspective_idx) > 0 else float("nan")
        warp_f1_0 = f1_score(warp_labels, warp_preds, pos_label=0,
                             zero_division=0) \
            if len(perspective_idx) > 0 else float("nan")

        print(f"\n── Subset Breakdown ──────────────────────────────────")
        print(f"  {'Subset':<25} {'Acc':>8} {'F1_0':>8} {'Recall_0':>9} {'N':>6}")
        print(f"  {'─' * 25} {'─' * 8} {'─' * 8} {'─' * 9} {'─' * 6}")
        print(f"  {'Perspective (primary)':<25} "
              f"{accuracy_score(warp_labels, warp_preds):>8.4f} "
              f"{warp_f1_0:>8.4f} "
              f"{recall_score(warp_labels, warp_preds, pos_label=0, zero_division=0):>9.4f} "
              f"{len(perspective_idx):>6}")
        print(f"  {'Real negatives only':<25} "
              f"{real_neg_acc:>8.4f} "
              f"{'—':>8} "
              f"{recall_score(real_neg_labels[real_out_mask], real_neg_preds[real_out_mask], pos_label=0, zero_division=0):>9.4f} "
              f"{int(real_out_mask.sum()):>6}")
        print(f"  {'Combined':<25} "
              f"{accuracy_score(labels, preds):>8.4f} "
              f"{metrics['f1_0']:>8.4f} "
              f"{metrics['recall_0']:>9.4f} "
              f"{len(labels):>6}")
        print(f"  {'─' * 25} {'─' * 8} {'─' * 8} {'─' * 9} {'─' * 6}")

    print("\nDone.")


if __name__ == "__main__":
    main()
