"""Convenience wrapper for the CLS adaptation stage."""

from __future__ import annotations

from torch import Tensor, nn

from .cls_head import CLSHead


class CLSAdaptationModel(nn.Module):
    """Joint encoder + CLS head used to produce an adapted encoder checkpoint."""

    def __init__(self, encoder: nn.Module, head: CLSHead | None = None, hidden_dim: int = 1024) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head or CLSHead(hidden_dim)

    def forward(self, images: Tensor) -> Tensor:
        features = self.encoder(images)
        return self.head(features.cls)
