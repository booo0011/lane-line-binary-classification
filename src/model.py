"""MobileNetV2-based binary classifier with lightweight spatial attention.

Architecture matches the final training notebook (train.ipynb) exactly:
  features (MobileNetV2) → LightSpatialAttention → AdaptiveAvgPool2d → Dropout(0.2) → Linear(1280, 1)

Total ~3.5M parameters (~2.0M trainable).
"""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class LightSpatialAttention(nn.Module):
    """Ultra-light spatial attention (~200 params).

    Tells the model "where to look" by gating feature maps with a learned
    spatial weight map derived from average-pool and max-pool along channels.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)     # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)   # (B, 1, H, W)
        attention = torch.cat([avg_out, max_out], dim=1) # (B, 2, H, W)
        attention = self.conv(attention)                  # (B, 1, H, W)
        return x * self.sigmoid(attention)


class LaneClassifier(nn.Module):
    """Lightweight lane-keeping perception model.

    MobileNetV2 backbone pre-trained on ImageNet, followed by a lightweight
    spatial attention module and a single linear head for binary classification.
    """

    def __init__(self):
        super().__init__()
        base_model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.features = base_model.features
        self.attention = LightSpatialAttention()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(base_model.last_channel, 1),   # single logit for binary classification
        )

    def forward(self, x):
        x = self.features(x)          # (B, 1280, 7, 7)
        x = self.attention(x)         # (B, 1280, 7, 7) — gated
        x = self.pool(x)              # (B, 1280, 1, 1)
        x = torch.flatten(x, 1)       # (B, 1280)
        x = self.classifier(x)        # (B, 1)  — raw logit
        return x
