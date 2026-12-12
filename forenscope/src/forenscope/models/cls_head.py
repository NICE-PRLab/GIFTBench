"""Image-level classifier used for encoder adaptation."""

from __future__ import annotations

from torch import Tensor, nn


class CLSHead(nn.Module):
    """DINOv2 CLS-token binary classifier used before decoder training."""

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, cls_token: Tensor) -> Tensor:
        return self.mlp(cls_token).squeeze(-1)
