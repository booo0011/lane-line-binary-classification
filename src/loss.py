"""Binary Focal Loss — mirrors the notebook implementation exactly.

Focal Loss addresses class imbalance by down-weighting well-classified examples,
allowing the model to focus on hard / ambiguous samples.
"""

import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """Focal Loss for binary classification.

    Parameters
    ----------
    alpha : float
        Weighting factor for the positive class (default 0.5).
    gamma : float
        Focusing parameter — larger values force the model to attend
        to harder examples (default 2.0).
    """

    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce_with_logits = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, inputs, targets):
        """inputs: (B, 1) raw logits;  targets: (B,) 0/1 floats."""
        bce_loss = self.bce_with_logits(inputs, targets.unsqueeze(1))
        pt = torch.exp(-bce_loss)           # p_t ∈ (0, 1]
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()
