"""Training loop matching the final notebook implementation exactly.

Supports three training modes:
  - baseline:  balanced train set + original val set
  - enhanced:  balanced train set + balanced val set + AUC monitoring
  - final_enhanced:  balanced train set with stronger augmentations + balanced val set

All modes use WeightedRandomSampler for 2:1 (IN:OUT) sampling, AMP mixed precision,
and early stopping on val_f1_0.
"""

import os

import numpy as np
import torch
import torch.amp
import torch.optim as optim
from sklearn.metrics import f1_score, recall_score, roc_auc_score, accuracy_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from .config import Config
from .model import LaneClassifier
from .loss import FocalLoss
from .utils import seed_everything


def build_weighted_sampler(dataset, weight_0=None, weight_1=None):
    """Build a WeightedRandomSampler with target ratio 2:1 (IN:OUT).

    The notebook defines:
        weight_0 = 1.0 / count_0
        weight_1 = 2.0 / count_1
    """
    labels = [int(row["label"])
              for _, row in dataset.df.iterrows()]
    count_0 = labels.count(0)
    count_1 = labels.count(1)

    if weight_0 is None:
        weight_0 = 1.0 / count_0 if count_0 > 0 else 0
    if weight_1 is None:
        weight_1 = 2.0 / count_1 if count_1 > 0 else 0

    sample_weights = [
        weight_1 if label == 1 else weight_0 for label in labels
    ]
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True)
    return sampler


def run_training(
    train_loader,
    val_loader,
    mode="enhanced",
    log_subdir=None,
    val_real_mask=None,
):
    """Run a full training loop.

    Parameters
    ----------
    train_loader : DataLoader
        Training data loader (with WeightedRandomSampler).
    val_loader : DataLoader
        Validation data loader.
    mode : str
        One of 'baseline', 'enhanced', or 'final_enhanced'.
        - baseline: log to runs/baseline, monitor f1_0 only
        - enhanced: log to runs/enhanced, monitor f1_0 + recall_0 + accuracy
        - final_enhanced: log to runs/final_enhanced, monitor f1_0 + AUC
    log_subdir : str or None
        Override the TensorBoard log subdirectory.
    val_real_mask : np.ndarray or None
        Boolean array marking real OUT_OF_LANE val samples. Used for
        the reference real_neg_accuracy metric only; does NOT affect
        early stopping.

    Returns
    -------
    dict with keys: model, best_f1_0, best_model_path
    """
    assert mode in ("baseline", "enhanced", "final_enhanced")

    seed_everything(Config.SEED)
    device = Config.DEVICE

    if log_subdir is None:
        log_subdir = {
            "baseline": "baseline",
            "enhanced": "enhanced",
            "final_enhanced": "final_enhanced",
        }[mode]

    # ── Model, criterion, optimizer, scaler ───────────────────────
    model = LaneClassifier().to(device)
    criterion = FocalLoss(alpha=Config.FL_ALPHA, gamma=Config.FL_GAMMA)
    optimizer = optim.AdamW(
        model.parameters(), lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda")

    writer = SummaryWriter(log_dir=os.path.join(
        Config.OUTPUT_DIR, "runs", log_subdir))

    best_val_f1_0 = -1.0
    patience_counter = 0
    best_model_path = os.path.join(
        Config.OUTPUT_DIR, f"best_model_{log_subdir}.pth")

    print(f"\n{'=' * 60}")
    print(f"  Training: {mode.upper()}  |  Device: {device}")
    print(f"  Epochs: {Config.EPOCHS}  |  Batch: {Config.BATCH_SIZE}")
    print(f"  LR: {Config.LR}  |  Weight Decay: {Config.WEIGHT_DECAY}")
    print(f"  Focal Loss: alpha={Config.FL_ALPHA}, gamma={Config.FL_GAMMA}")
    print(f"  Early Stop Patience: {Config.PATIENCE}")
    print(f"{'=' * 60}\n")

    for epoch in range(Config.EPOCHS):
        # ── Train ─────────────────────────────────────────────────
        model.train()
        train_loss = 0.0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(imgs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── Validate ──────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                probs = torch.sigmoid(outputs).squeeze(1)
                preds = (probs > 0.5).float()
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss /= len(val_loader)

        labels_np = np.array(all_labels)
        preds_np = np.array(all_preds)
        probs_np = np.array(all_probs)

        val_f1_0 = f1_score(labels_np, preds_np, pos_label=0, zero_division=0)
        val_recall_0 = recall_score(
            labels_np, preds_np, pos_label=0, zero_division=0)
        accuracy = float((torch.tensor(all_preds) ==
                         torch.tensor(all_labels)).float().mean().item())

        # AUC requires at least one sample of each class
        val_auc = roc_auc_score(all_labels, all_probs) \
            if len(set(all_labels)) > 1 else float("nan")

        # Compute real negative accuracy (reference metric, NOT used for
        # early stopping).  If no mask provided, skip this metric.
        val_real_neg_acc = float("nan")
        if val_real_mask is not None and val_real_mask.any():
            mask = np.array(val_real_mask, dtype=bool)
            if mask.sum() > 0:
                val_real_neg_acc = accuracy_score(
                    np.array(all_labels)[mask],
                    np.array(all_preds)[mask],
                )

        # ── Logging ───────────────────────────────────────────────
        print(
            f"Epoch [{epoch+1}/{Config.EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Acc: {accuracy:.4f} | Val F1_0: {val_f1_0:.4f}"
            + (f" | Val AUC: {val_auc:.4f}" if mode != "baseline" else "")
        )
        if val_real_mask is not None and val_real_mask.any():
            print(
                f"  -> Real Negative Accuracy (reference): "
                f"{val_real_neg_acc:.4f} (N={val_real_mask.sum()})")

        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Metric/Val_Acc", accuracy, epoch)
        writer.add_scalar("Metric/Val_F1_0", val_f1_0, epoch)
        writer.add_scalar("Metric/Val_Recall_0", val_recall_0, epoch)

        if mode != "baseline":
            writer.add_scalar("Metric/Val_AUC", val_auc, epoch)

        if val_real_mask is not None:
            writer.add_scalar(
                "Metric/Val_Real_Neg_Acc", val_real_neg_acc, epoch)

        # ── Early stopping on val_f1_0 ────────────────────────────
        if val_f1_0 > best_val_f1_0:
            best_val_f1_0 = val_f1_0
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Saved new best model with F1_0: {best_val_f1_0:.4f}"
                  + (f" & AUC: {val_auc:.4f}" if mode != "baseline" else ""))
        else:
            patience_counter += 1
            if patience_counter >= Config.PATIENCE:
                print(f"Early stopping triggered at epoch {epoch+1}!")
                break

    writer.close()
    print(f"\n{mode.upper()} Training Complete. Best F1_0: {best_val_f1_0:.4f}")

    return {
        "model": model,
        "best_f1_0": best_val_f1_0,
        "best_model_path": best_model_path,
    }
