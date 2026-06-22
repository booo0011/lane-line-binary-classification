"""Evaluation utilities matching the notebook implementation.

Computes accuracy, F1/Recall/Precision (with focus on OUT_OF_LANE class),
AUC, confusion matrix, and classification report.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@torch.no_grad()
def evaluate_model(model, data_loader, device):
    """Run inference on a data loader and return predictions & labels.

    Returns
    -------
    all_labels : np.ndarray
    all_preds : np.ndarray
    all_probs : np.ndarray
    """
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []

    for imgs, labels in data_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        probs = torch.sigmoid(outputs).squeeze(1).cpu().numpy()
        preds = (probs > 0.5).astype(np.float32)
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    return (np.array(all_labels, dtype=np.int64),
            np.array(all_preds, dtype=np.int64),
            np.array(all_probs, dtype=np.float64))


def compute_metrics(all_labels, all_preds, all_probs):
    """Compute all key classification metrics.

    Focuses on OUT_OF_LANE (class 0) recall / F1 because missing an
    out-of-lane event carries the highest safety cost.
    """
    try:
        auc = roc_auc_score(all_labels, all_probs) \
            if len(set(all_labels)) > 1 else 0.0
    except ValueError:
        auc = 0.0

    return {
        "accuracy":    accuracy_score(all_labels, all_preds),
        "f1_0":        f1_score(all_labels, all_preds, pos_label=0, zero_division=0),
        "f1_1":        f1_score(all_labels, all_preds, pos_label=1, zero_division=0),
        "precision_0": precision_score(all_labels, all_preds, pos_label=0, zero_division=0),
        "recall_0":    recall_score(all_labels, all_preds, pos_label=0, zero_division=0),
        "precision_1": precision_score(all_labels, all_preds, pos_label=1, zero_division=0),
        "recall_1":    recall_score(all_labels, all_preds, pos_label=1, zero_division=0),
        "auc":         auc,
    }


def print_classification_report(all_labels, all_preds, all_probs):
    """Print full evaluation results."""
    metrics = compute_metrics(all_labels, all_preds, all_probs)

    print(f"\n{'=' * 55}")
    print("  Evaluation Results")
    print(f"{'=' * 55}")
    print(f"  Accuracy:     {metrics['accuracy']:.4f}")
    print(f"  F1_0 (OUT):   {metrics['f1_0']:.4f}")
    print(f"  Recall_0:     {metrics['recall_0']:.4f}")
    print(f"  Precision_0:  {metrics['precision_0']:.4f}")
    print(f"  AUC:          {metrics['auc']:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(
        all_labels, all_preds,
        target_names=["OUT_OF_LANE (0)", "IN_LANE (1)"],
        zero_division=0,
    ))
    print(f"Confusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

    return metrics
