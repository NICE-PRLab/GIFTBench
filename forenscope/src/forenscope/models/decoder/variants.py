"""Explicit decoder variants used for controlled experiments."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .blocks import BoundedFiLM, LateralNode, UpsampleBlock, fusion_block
from .late import DecoderOutput, LateLayerScaleDecoder
from .mixer import build_mixer


class NoCLSDecoder(LateLayerScaleDecoder):
    """Structural no-CLS control: the conditioning branch is not constructed."""

    def __init__(self, **kwargs) -> None:
        kwargs["use_cls"] = False
        super().__init__(**kwargs)


class H37OnlyDecoder(nn.Module):
    """H37-only branch with the same decoder tail and optional CLS-FiLM."""

    def __init__(
        self,
        feature_layers: Sequence[int] = (8, 11, 14, 17),
        in_channels: int = 1024,
        channels: int = 128,
        image_size: int = 1036,
        mixer: str = "static",
        use_cls: bool = True,
        film19_strength: float = 1.0,
        film37_strength: float = 0.25,
    ) -> None:
        super().__init__()
        self.feature_layers = tuple(feature_layers)
        self.image_size = image_size
        self.channels = channels
        self.nodes = nn.ModuleDict({
            f"l{layer}_s37": LateralNode(in_channels, channels, 37)
            for layer in self.feature_layers
        })
        self.mixer37 = build_mixer(mixer, channels, len(self.feature_layers))
        self.use_cls = use_cls
        if use_cls:
            self.film37_strength = float(film37_strength)
            self.cond_net = nn.Sequential(
                nn.Linear(in_channels, 256), nn.ReLU(inplace=True), nn.Linear(256, 256)
            )
            self.film37 = BoundedFiLM(256, channels)
        self.fuse37 = fusion_block(channels)
        self.fuse74 = fusion_block(channels)
        self.up = nn.ModuleList(UpsampleBlock(channels) for _ in range(4))
        self.final = nn.Conv2d(channels, 1, 3, padding=1)
        self.aux = nn.ModuleDict({"37": nn.Conv2d(channels, 1, 1)})

    def forward(self, patch_features: Sequence[Tensor], cls_token: Optional[Tensor] = None) -> DecoderOutput:
        if len(patch_features) != len(self.feature_layers):
            raise ValueError("wrong number of patch feature maps")
        if self.use_cls and cls_token is None:
            raise ValueError("cls_token is required when use_cls=True")
        projected = tuple(
            self.nodes[f"l{layer}_s37"](feature)
            for layer, feature in zip(self.feature_layers, patch_features)
        )
        h37, weights = self.mixer37(projected)
        if self.use_cls:
            condition = self.cond_net(cls_token)
            h37 = self.film37(h37, condition, strength=self.film37_strength)
        h19_zero = torch.zeros(
            (h37.shape[0], h37.shape[1], 19, 19), device=h37.device, dtype=h37.dtype
        )
        x = self.fuse37(torch.cat([
            F.interpolate(h19_zero, size=h37.shape[-2:], mode="bilinear", align_corners=False), h37
        ], dim=1))
        h74_zero = torch.zeros(
            (h37.shape[0], h37.shape[1], 74, 74), device=h37.device, dtype=h37.dtype
        )
        x = self.fuse74(torch.cat([
            F.interpolate(x, size=h74_zero.shape[-2:], mode="bilinear", align_corners=False), h74_zero
        ], dim=1))
        aux = {37: self.aux["37"](h37)}
        for block, size in zip(self.up, (148, 296, 592, self.image_size)):
            x = block(x, target_size=(size, size))
        return DecoderOutput(logits=self.final(x), aux=aux, weights={37: weights}, features={37: h37})


class SingleDepthMultiScaleDecoder(LateLayerScaleDecoder):
    """F17-only multi-scale control.

    The decoder retains H19/H37/H74 and CLS-FiLM, but receives one selected
    depth (normally F17) instead of four depth features.
    """

    def __init__(self, feature_layer: int = 17, **kwargs) -> None:
        kwargs["feature_layers"] = (feature_layer,)
        super().__init__(**kwargs)
