"""ONNX Runtime validation-set inference with visualization.

Loads the exported ONNX model, runs inference on the full validation set,
and generates a multi-panel result figure saved as a PNG.
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import onnxruntime as ort
from torchvision import transforms as T
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.transforms import IMAGENET_MEAN, IMAGENET_STD

# ── Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ONNX_PATH = PROJECT_ROOT / "output" / "best_model_final_enhanced.onnx"
VAL_CSV = PROJECT_ROOT / "output" / "val_balanced.csv"
OUTPUT_PNG = PROJECT_ROOT / "results" / "onnx_val_inference_results.png"

IMG_SIZE = (224, 224)
BATCH_SIZE = 64


def preprocess(bgr_image):
    """RGB → ROI crop [160:710] → Resize 224 → ToTensor → Normalize."""
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    roi = rgb[160:710, :]
    transform = T.Compose([
        T.ToPILImage(),
        T.Resize(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transform(roi)


def load_validation_data(csv_path):
    """Load validation CSV and batch-preprocess all images."""
    df = pd.read_csv(csv_path)
    images = []
    labels = []
    paths = []
    skipped = 0

    for _, row in df.iterrows():
        img_path = row["img_path"]
        full_path = os.path.join(PROJECT_ROOT, img_path) if not os.path.isabs(img_path) else img_path
        bgr = cv2.imread(full_path)
        if bgr is None:
            skipped += 1
            continue
        tensor = preprocess(bgr)
        images.append(tensor.numpy().astype(np.float32))
        labels.append(int(row["label"]))
        paths.append(img_path)

    if skipped:
        print(f"[WARN] Skipped {skipped} unreadable images")
    images = np.stack(images, axis=0)
    labels = np.array(labels, dtype=np.int64)
    print(f"Loaded {len(images)} validation samples")
    return images, labels, paths


def run_onnx_inference(session, images):
    """Batch-infer through ONNX Runtime, return probabilities."""
    input_name = session.get_inputs()[0].name
    all_probs = []
    n = len(images)
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        batch = images[start:end]
        logits = session.run(None, {input_name: batch})[0]
        probs = 1.0 / (1.0 + np.exp(-logits[:, 0]))
        all_probs.append(probs)
    return np.concatenate(all_probs)


def plot_results(labels, probs, preds, paths, output_path):
    """Generate a sample-predictions grid figure."""
    n = len(labels)

    n_show = 8
    rng = np.random.RandomState(42)
    idxs = rng.choice(n, n_show, replace=False)

    cols = 4
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(16, 9))
    fig.suptitle(
        f"ONNX Runtime — Sample Predictions (best_model_final_enhanced.onnx)\n"
        f"Green = correct  |  Red = wrong  |  T=True  P=Pred  conf=confidence",
        fontsize=13, fontweight="bold",
    )

    for k, idx in enumerate(idxs):
        ax = axes[k // cols][k % cols]
        full = os.path.join(PROJECT_ROOT, paths[idx]) if not os.path.isabs(paths[idx]) else paths[idx]
        bgr = cv2.imread(full)
        if bgr is None:
            ax.axis("off")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        roi = rgb[160:710, :]

        true_lbl = "IN_LANE" if labels[idx] == 1 else "OUT_OF_LANE"
        pred_lbl = "IN_LANE" if preds[idx] == 1 else "OUT_OF_LANE"
        conf = probs[idx] if preds[idx] == 1 else 1 - probs[idx]
        correct = labels[idx] == preds[idx]
        color = "green" if correct else "red"

        ax.imshow(roi)
        ax.axis("off")
        ax.set_title(
            f"T: {true_lbl}\nP: {pred_lbl}  |  conf={conf:.3f}",
            fontsize=10, color=color, fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[OK] Result figure saved to: {output_path}")


def main():
    print(f"ONNX model : {ONNX_PATH}")
    print(f"Val CSV   : {VAL_CSV}")

    # ── Create ONNX Runtime session ──────────────────────────────
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(str(ONNX_PATH), sess_opts, providers=providers)
    print(f"Providers: {session.get_providers()}")

    # ── Load data ────────────────────────────────────────────────
    images, labels, paths = load_validation_data(str(VAL_CSV))

    # ── Inference ────────────────────────────────────────────────
    print("Running ONNX inference ...")
    probs = run_onnx_inference(session, images)
    preds = (probs >= 0.5).astype(np.int64)

    # ── Quick console report ─────────────────────────────────────
    acc = accuracy_score(labels, preds)
    f1_0 = f1_score(labels, preds, pos_label=0)
    f1_1 = f1_score(labels, preds, pos_label=1)
    cm = confusion_matrix(labels, preds)
    print(f"\n── ONNX Validation Results ──")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1 (OUT) : {f1_0:.4f}")
    print(f"  F1 (IN)  : {f1_1:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

    # ── Plot ─────────────────────────────────────────────────────
    plot_results(labels, probs, preds, paths, str(OUTPUT_PNG))
    print("Done.")


if __name__ == "__main__":
    main()
