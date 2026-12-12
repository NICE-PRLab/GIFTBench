"""Layer-mixing policies used by the late decoder."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

import torch
from torch import Tensor, nn


class LayerMixer(nn.Module, ABC):
    """Combine one feature map per requested transformer layer."""

    num_layers: int

    @abstractmethod
    def forward(self, features: Tuple[Tensor, ...]) -> Tuple[Tensor, Tensor]:
        """Return the mixed feature and per-image weights ``[B, L]``."""

    @abstractmethod
    def current_weights(self) -> Tensor:
        """Return the global or representative layer weights ``[L]``."""


class StaticLayerMixer(LayerMixer):
    """Trainable, input-independent softmax weights.

    This is the final ForenScope mixer. Each spatial scale owns an
    independent set of logits; the weights are global parameters rather than
    image-dependent routing scores.
    """

    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        self.num_layers = int(num_layers)
        self.logits = nn.Parameter(torch.zeros(self.num_layers))

    def forward(self, features: Tuple[Tensor, ...]) -> Tuple[Tensor, Tensor]:
        _validate_features(features, self.num_layers)
        weights = torch.softmax(self.logits, dim=0)
        mixed = sum(weight * feature for weight, feature in zip(weights, features))
        return mixed, weights.unsqueeze(0).expand(features[0].shape[0], -1)

    def current_weights(self) -> Tensor:
        return torch.softmax(self.logits.detach(), dim=0)


class EqualLayerMixer(LayerMixer):
    """Fixed equal layer weights for the inference-only equal-mixer control."""

    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        self.num_layers = int(num_layers)

    def forward(self, features: Tuple[Tensor, ...]) -> Tuple[Tensor, Tensor]:
        _validate_features(features, self.num_layers)
        weights = features[0].new_full((self.num_layers,), 1.0 / self.num_layers)
        mixed = sum(weight * feature for weight, feature in zip(weights, features))
        return mixed, weights.unsqueeze(0).expand(features[0].shape[0], -1)

    def current_weights(self) -> Tensor:
        return torch.full((self.num_layers,), 1.0 / self.num_layers)


class DynamicLayerMixer(LayerMixer):
    """Optional historical input-dependent mixer.

    This is the earlier input-dependent dynamic mixer. It is intentionally
    separate from the final static strategy.
    """

    def __init__(self, channels: int = 128, num_layers: int = 4) -> None:
        super().__init__()
        if channels <= 0 or num_layers <= 0:
            raise ValueError("channels and num_layers must be positive")
        self.channels = int(channels)
        self.num_layers = int(num_layers)
        # ``score`` keeps the historical dynamic-mixer checkpoint name.
        self.score = nn.ModuleList(nn.Linear(channels, 1) for _ in range(num_layers))

    def forward(self, features: Tuple[Tensor, ...]) -> Tuple[Tensor, Tensor]:
        _validate_features(features, self.num_layers)
        pooled = [feature.mean(dim=(2, 3)) for feature in features]
        scores = torch.cat([head(value) for head, value in zip(self.score, pooled)], dim=1)
        weights = torch.softmax(scores, dim=1)
        mixed = sum(weights[:, index, None, None, None] * feature for index, feature in enumerate(features))
        return mixed, weights

    def current_weights(self) -> Tensor:
        # There is no single global weight for a dynamic mixer; report the
        # uniform prior as a shape-compatible summary.
        return torch.full((self.num_layers,), 1.0 / self.num_layers)


def _validate_features(features: Tuple[Tensor, ...], num_layers: int) -> None:
    if len(features) != num_layers:
        raise ValueError(f"expected {num_layers} feature maps, got {len(features)}")
    shape = features[0].shape
    if len(shape) != 4:
        raise ValueError("feature maps must have shape [B, C, H, W]")
    for feature in features[1:]:
        if feature.shape != shape:
            raise ValueError("all feature maps passed to a mixer must share a shape")


def build_mixer(kind: str, channels: int, num_layers: int) -> LayerMixer:
    kind = kind.lower()
    if kind == "static":
        return StaticLayerMixer(num_layers)
    if kind == "equal":
        return EqualLayerMixer(num_layers)
    if kind == "dynamic":
        return DynamicLayerMixer(channels, num_layers)
    raise ValueError(f"unknown layer mixer: {kind}")
