#!/usr/bin/env python3
"""Generate confusion matrix figure for Final Enhanced model."""

import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Confusion matrix data ─────────────────────────────────────────
cm = np.array([[126, 54],
               [1,   721]])

class_names = ["OUT_OF_LANE", "IN_LANE"]
acc = 0.9390
f1_0 = 0.8208
recall_0 = 0.7000
auc_val = 0.9662

# ── Publication styling ───────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# ── Colors ────────────────────────────────────────────────────────
C_CORRECT = "#D6EAF8"   # light blue for diagonal
C_ERROR   = "#FADBD8"   # light red for off-diagonal
C_ACCENT  = "#1A5276"   # dark blue for text
C_RED     = "#C0392B"   # red for FN/FP text
C_GREEN   = "#1E8449"   # green for TN/TP text

# ── Plot ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5.5))

im = ax.matshow(cm, cmap="Blues", alpha=0.25)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(class_names, fontsize=12, fontweight="bold")
ax.set_yticklabels(class_names, fontsize=12, fontweight="bold")
ax.xaxis.set_ticks_position("bottom")
ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold", labelpad=10)
ax.set_ylabel("True Label", fontsize=12, fontweight="bold", labelpad=10)

# ── Annotate cells ────────────────────────────────────────────────
cell_colors = {
    (0, 0): C_GREEN,   # TN
    (0, 1): C_RED,     # FP
    (1, 0): C_RED,     # FN
    (1, 1): C_GREEN,   # TP
}
cell_labels = {
    (0, 0): "TN",
    (0, 1): "FP",
    (1, 0): "FN",
    (1, 1): "TP",
}

for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                fontsize=32, fontweight="bold", color=cell_colors[(i, j)])
        ax.text(j, i + 0.32, cell_labels[(i, j)], ha="center", va="center",
                fontsize=9, color=cell_colors[(i, j)], fontweight="bold")

# ── Title & metrics ───────────────────────────────────────────────
ax.set_title(
    "Final Enhanced Model — Confusion Matrix\n"
    f"Accuracy={acc:.4f}  |  F1(OUT)={f1_0:.4f}  |  Recall(OUT)={recall_0:.4f}  |  AUC={auc_val:.4f}",
    fontsize=12, fontweight="bold", pad=18, color=C_ACCENT,
)

# ── Derived metrics overlay ───────────────────────────────────────
tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
precision_0 = tn / (tn + fn) if (tn + fn) > 0 else 0

info_text = (
    f"Precision(OUT) = {precision_0:.4f}\n"
    f"Specificity      = {tn / (tn + fp):.4f}\n"
    f"NPV                 = {tp / (tp + fp):.4f}"
)
ax.text(1.45, 0.5, info_text, transform=ax.transData, fontsize=9,
        va="center", fontfamily="monospace", color="#555555",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8F9FA",
                  edgecolor="#DEE2E6", linewidth=0.8))

# ── Save ──────────────────────────────────────────────────────────
for fmt, ext in [("pdf", ".pdf"), ("png", ".png")]:
    path = OUTPUT_DIR / f"final_enhanced_confusion_matrix{ext}"
    fig.savefig(str(path), dpi=300, facecolor="white", edgecolor="none")
    size_kb = os.path.getsize(path) / 1024
    print(f"  {ext.upper():4s}: {path}  ({size_kb:.0f} KB)")

plt.close(fig)
print("\nDone.")
