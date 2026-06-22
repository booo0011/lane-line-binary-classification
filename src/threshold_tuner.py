"""Adaptive decision-threshold search — compensates for small-model calibration."""

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def find_optimal_threshold(probs, labels, metric="f1_0",
                           search_range=(0.3, 0.7), steps=200):
    """Grid-search the threshold that maximises the chosen metric.

    Parameters
    ----------
    probs : np.ndarray
        Positive-class (IN_LANE) probabilities.
    labels : np.ndarray
        Ground-truth labels (0/1).
    metric : str
        'f1_0' — maximise OUT_OF_LANE F1.
    search_range : tuple
        (low, high) thresholds to scan.
    steps : int
        Number of grid points.

    Returns
    -------
    best_threshold : float
    best_metrics : dict
    """
    best_threshold = 0.5
    best_score = -np.inf
    best_metrics = None

    for t in np.linspace(search_range[0], search_range[1], steps):
        preds = (probs >= t).astype(int)
        f1_0 = f1_score(labels, preds, pos_label=0, zero_division=0)
        rec0 = recall_score(labels, preds, pos_label=0, zero_division=0)

        if metric == "f1_0":
            score = f1_0
        elif metric == "recall_0_constrained":
            score = f1_0 if rec0 >= 0.85 else -1.0
        else:
            score = f1_0

        if score > best_score:
            best_score = score
            best_threshold = t
            best_metrics = {
                "threshold": t,
                "f1_0": f1_0,
                "recall_0": rec0,
                "precision_0": precision_score(
                    labels, preds, pos_label=0, zero_division=0),
            }

    print(f"\nAdaptive threshold: {best_threshold:.4f} "
          f"(F1_0={best_metrics['f1_0']:.4f})")
    return best_threshold, best_metrics
