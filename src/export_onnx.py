"""ONNX export — matches the notebook implementation exactly.

Exports the trained LaneClassifier to ONNX format with:
  - Opset version 18
  - Dynamic batch size
  - Constant folding enabled
"""

import os

import torch

from .config import Config
from .model import LaneClassifier


def export_to_onnx(model_path, onnx_path):
    """Export a trained model checkpoint to ONNX format.

    Parameters
    ----------
    model_path : str
        Path to the .pth checkpoint (state_dict).
    onnx_path : str
        Output path for the .onnx file.
    """
    model = LaneClassifier()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    dummy_input = torch.randn(1, 3, Config.IMG_SIZE[0], Config.IMG_SIZE[1])

    print(f"Exporting model to {onnx_path} ...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        dynamo=False,  # TorchScript exporter — no onnxscript required
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"[OK] ONNX exported: {onnx_path} ({size_mb:.2f} MB)")
    return onnx_path
