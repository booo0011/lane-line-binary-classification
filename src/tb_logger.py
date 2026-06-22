"""TensorBoard logging wrapper."""

import os

from torch.utils.tensorboard import SummaryWriter


class TBLogger:
    """Log scalar metrics and PR curves to independent group directories."""

    def __init__(self, group="baseline", tb_root="runs"):
        log_dir = os.path.join(tb_root, group)
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)
        self.group = group

    def log_epoch(self, epoch, metrics: dict):
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, epoch)

    def log_pr_curve(self, labels, probs, epoch, tag="val/PR_curve_label0"):
        labels_inv = 1 - labels
        probs_inv = 1 - probs
        self.writer.add_pr_curve(tag, labels_inv, probs_inv, epoch)

    def close(self):
        self.writer.close()
