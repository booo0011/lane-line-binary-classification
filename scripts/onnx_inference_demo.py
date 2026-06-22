"""ONNX Runtime inference demo for Lane Line Binary Classification.

Exports the best model to ONNX and runs inference on test images,
comparing ONNX Runtime results against PyTorch for correctness.
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def preprocess(bgr_image, img_size=(224, 224)):
    """Apply the exact same preprocessing as the training pipeline.

    1. Convert BGR to RGB
    2. Crop ROI [160:710, :]  (remove sky and hood)
    3. Resize to img_size
    4. Convert to tensor and apply ImageNet normalization
    """
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    roi = rgb[160:710, :]

    from torchvision import transforms as T
    transform = T.Compose([
        T.ToPILImage(),
        T.Resize(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(roi)
    return tensor


def export_onnx(model_path, onnx_path):
    """Export PyTorch model to ONNX using TorchScript-based exporter."""
    import torch
    from src.model import LaneClassifier

    print(f"Loading checkpoint: {model_path}")
    model = LaneClassifier()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)

    print(f"Exporting to: {onnx_path}")
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        dynamo=False,  # legacy TorchScript exporter
    )
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"[OK] ONNX exported: {onnx_path} ({size_mb:.2f} MB)")


def verify_onnx(onnx_path):
    """Validate the ONNX model structure."""
    import onnx
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    print(f"[OK] ONNX model verified — opset {model.opset_import[0].version}")


def create_onnx_session(onnx_path):
    """Create an optimized ONNX Runtime inference session."""
    import onnxruntime as ort

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Try CUDA first, fall back to CPU
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(onnx_path, sess_options, providers=providers)
    print(f"[OK] ONNX Runtime session created — providers: {session.get_providers()}")
    return session


def pytorch_inference(model_path, tensor):
    """Run PyTorch inference for comparison."""
    import torch
    from src.model import LaneClassifier

    model = LaneClassifier()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    with torch.no_grad():
        logit = model(tensor.unsqueeze(0)).item()
    return 1.0 / (1.0 + np.exp(-logit)), logit


def onnx_inference(session, tensor):
    """Run ONNX Runtime inference."""
    input_name = session.get_inputs()[0].name
    inp = tensor.unsqueeze(0).numpy().astype(np.float32)
    logit = float(session.run(None, {input_name: inp})[0][0, 0])
    return 1.0 / (1.0 + np.exp(-logit)), logit


def main():
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    MODEL_PATH = PROJECT_ROOT / "output" / "best_model_final_enhanced.pth"
    ONNX_PATH = PROJECT_ROOT / "output" / "best_model_final_enhanced.onnx"

    # ── Step 1: Export to ONNX (skip if already fresh) ──────────────
    export_onnx(str(MODEL_PATH), str(ONNX_PATH))
    verify_onnx(str(ONNX_PATH))

    # ── Step 2: Create ONNX Runtime session ─────────────────────────
    session = create_onnx_session(str(ONNX_PATH))

    # ── Step 3: Find test images ────────────────────────────────────
    test_dir = PROJECT_ROOT / "data" / "tusimple" / "test_set" / "clips"
    if not test_dir.exists():
        print(f"[WARN] Test images not found at {test_dir}")
        print("Skipping inference demo. ONNX model is ready at:", ONNX_PATH)
        return

    jpg_files = sorted(test_dir.rglob("*.jpg"))[:3]  # pick 3
    print(f"\n{'='*60}")
    print(f"Running inference on {len(jpg_files)} test images")
    print(f"{'='*60}")

    for img_path in jpg_files:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        tensor = preprocess(bgr)

        # PyTorch baseline
        t0 = time.perf_counter()
        pt_prob, pt_logit = pytorch_inference(str(MODEL_PATH), tensor)
        pt_ms = (time.perf_counter() - t0) * 1000

        # ONNX Runtime
        t0 = time.perf_counter()
        ort_prob, ort_logit = onnx_inference(session, tensor)
        ort_ms = (time.perf_counter() - t0) * 1000

        label = "IN_LANE" if ort_prob >= 0.5 else "OUT_OF_LANE"
        match = "OK" if abs(pt_prob - ort_prob) < 1e-5 else "MISMATCH"

        print(f"\nImage: {img_path.name}")
        print(f"  PyTorch  — logit={pt_logit:.4f}  prob={pt_prob:.4f}  ({pt_ms:.2f} ms)")
        print(f"  ONNX RT  — logit={ort_logit:.4f}  prob={ort_prob:.4f}  ({ort_ms:.2f} ms)")
        print(f"  Result: {label} (confidence={max(ort_prob, 1-ort_prob):.4f})  {match}")

    # ── Step 4: Batch inference benchmark ───────────────────────────
    print(f"\n{'='*60}")
    print("Batch inference benchmark (batch_size=32)")
    print(f"{'='*60}")

    input_name = session.get_inputs()[0].name
    batch = np.random.randn(32, 3, 224, 224).astype(np.float32)

    # Warmup
    for _ in range(10):
        session.run(None, {input_name: batch})

    # Timed
    n_iters = 100
    t0 = time.perf_counter()
    for _ in range(n_iters):
        session.run(None, {input_name: batch})
    total = time.perf_counter() - t0
    fps = (n_iters * 32) / total
    print(f"  {fps:.0f} FPS  ({total/n_iters*1000:.2f} ms/batch)")

    print(f"\n[OK] Done. ONNX model: {ONNX_PATH}")


if __name__ == "__main__":
    main()
