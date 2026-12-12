"""Protocols shared by backbones and the decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, Tuple

from torch import Tensor


@dataclass
class FeatureBatch:
    """Features consumed by the localization decoder.

    ``patches`` are ordered according to the configured target layers and have
    shape ``[B, C, H, W]``.  ``cls`` is the image-level token ``[B, C]``.
    """

    patches: Tuple[Tensor, ...]
    cls: Tensor
    layers: Tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.patches) != len(self.layers):
            raise ValueError("patches and layers must have the same length")


class FeatureEncoder(Protocol):
    """Minimal encoder contract used by training and evaluation."""

    def forward(self, images: Tensor) -> FeatureBatch:
        ...

    def __call__(self, images: Tensor) -> FeatureBatch:
        ...


def select_patch_features(feature_batch: FeatureBatch, layers: Sequence[int]) -> Tuple[Tensor, ...]:
    """Select decoder-requested layers from an encoder feature batch."""

    positions = {layer: index for index, layer in enumerate(feature_batch.layers)}
    missing = [layer for layer in layers if layer not in positions]
    if missing:
        raise ValueError(f"encoder did not emit requested layers: {missing}")
    return tuple(feature_batch.patches[positions[layer]] for layer in layers)
