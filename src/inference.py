"""Production inference interface — PyTorch and ONNX backends."""

import cv2
import numpy as np
import torch

from .model import LaneClassifier
from .transforms import get_val_transform


class LaneDetector:
    """Lane IN/OUT binary classifier with PyTorch or ONNX backend.

    Parameters
    ----------
    model_path : str
        Path to .pth checkpoint or .onnx file.
    backend : str
        'pytorch' or 'onnx'.
    device : str
        torch device (ignored for ONNX).
    threshold : float
        Decision threshold (default 0.5).
    img_size : tuple
        Input resize dimensions, default (224, 224).
    """

    def __init__(self, model_path, backend="pytorch",
                 device=None, threshold=0.5, img_size=(224, 224)):
        self.threshold = threshold
        self.img_size = img_size
        self.backend = backend
        self.transform = get_val_transform(img_size)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if backend == "pytorch":
            self.device = torch.device(device)
            self.model = LaneClassifier()
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device, weights_only=True))
            self.model.to(self.device).eval()

        elif backend == "onnx":
            import onnxruntime as ort
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
            self.session = ort.InferenceSession(
                model_path, sess_options,
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name
        else:
            raise ValueError(f"Unknown backend: {backend}")

    @torch.no_grad()
    def predict(self, bgr_image):
        """Run inference on an OpenCV BGR image.

        Returns a dict with:
            label: "IN_LANE" or "OUT_OF_LANE"
            confidence: probability of the predicted class
            raw_prob: probability of IN_LANE (class 1)
        """
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        # Crop ROI [160:710] as defined in the notebook
        roi = rgb[160:710, :]
        tensor = self.transform(roi)

        if self.backend == "pytorch":
            inp = tensor.unsqueeze(0).to(self.device)
            logit = self.model(inp).item()
        else:
            inp = tensor.unsqueeze(0).numpy().astype(np.float32)
            logit = float(
                self.session.run(None, {self.input_name: inp})[0][0])

        prob = float(1 / (1 + np.exp(-logit)))
        label = "IN_LANE" if prob >= self.threshold else "OUT_OF_LANE"
        return {
            "label": label,
            "confidence": prob if label == "IN_LANE" else 1.0 - prob,
            "raw_prob": prob,
        }
