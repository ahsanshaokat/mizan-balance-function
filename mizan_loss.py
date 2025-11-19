import torch
import torch.nn as nn


class MizanLoss(nn.Module):
    """Scale-invariant, relative-imbalance loss.

    L_mizan(x, y) = |x - y|^p / (|x|^p + |y|^p + eps)

    - p in [1, 2] controls strictness
    - eps avoids division by zero
    """

    def __init__(self, p: float = 2.0, eps: float = 1e-8):
        super().__init__()
        self.p = p
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(y_pred - y_true)
        num = diff ** self.p
        denom = torch.abs(y_pred) ** self.p + torch.abs(y_true) ** self.p + self.eps
        loss = num / denom
        return loss.mean()

class CombinedMSE_MizanLoss(nn.Module):
    """Combined loss: MSE + lambda * Mizan.

    - MSE drives fast convergence on absolute error
    - Mizan enforces proportional, scale-invariant balance
    """

    def __init__(self, p: float = 2.0, eps: float = 1e-8, lambda_mizan: float = 0.1):
        super().__init__()
        self.mse = nn.MSELoss()
        self.mizan = MizanLoss(p=p, eps=eps)
        self.lambda_mizan = lambda_mizan

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor):
        mse_loss = self.mse(y_pred, y_true)
        mizan_loss = self.mizan(y_pred, y_true)
        total_loss = mse_loss + self.lambda_mizan * mizan_loss
        return total_loss, mse_loss, mizan_loss