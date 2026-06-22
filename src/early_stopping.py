"""Early-stopping tracker — included for backward compatibility.

Primary training uses Config.PATIENCE directly in the training loop.
"""

import numpy as np
import torch


class EarlyStopping:
    """Stop training when val_f1_0 fails to improve for `patience` epochs."""

    def __init__(self, patience=8, min_delta=0.001, checkpoint_path="best.pth"):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.best_f1_0 = -np.inf
        self.best_val_loss = np.inf
        self.counter = 0
        self.early_stop = False

    def step(self, val_f1_0, val_loss, model, epoch, extra_info=None):
        improved = val_f1_0 > self.best_f1_0 + self.min_delta
        if improved:
            self.best_f1_0 = val_f1_0
            self.best_val_loss = val_loss
            self.counter = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_f1_0": val_f1_0,
                "val_loss": val_loss,
                "extra": extra_info or {},
            }, self.checkpoint_path)
            print(f"  [OK] Best model saved (val_f1_0={val_f1_0:.4f}, epoch={epoch})")
            return True
        else:
            self.counter += 1
            print(f"  -- EarlyStopping: {self.counter}/{self.patience} "
                  f"(best val_f1_0={self.best_f1_0:.4f})")
            if self.counter >= self.patience:
                self.early_stop = True
                print(f"  [XX] Early stop triggered at epoch {epoch}")
            return False
