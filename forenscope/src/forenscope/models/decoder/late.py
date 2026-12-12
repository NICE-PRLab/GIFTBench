"""Late multi-scale decoder shared by the final ForenScope and its variants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...config import DecoderConfig
from .blocks import BoundedFiLM, LateralNode, UpsampleBlock, fusion_block
from .mixer import build_mixer


@dataclass
class DecoderOutput:
    logits: Tensor
    aux: Dict[int, Tensor]
    weights: Dict[int, Tensor]
    features: Dict[int, Tensor] = field(default_factory=dict)

    def __iter__(self):
        """Allow migration code to keep using ``final, aux, weights = output``."""

        yield self.logits
        yield self.aux
        yield self.weights


class LateLayerScaleDecoder(nn.Module):
    """Fuse layer-mixed H19/H37/H74 features and predict a mask."""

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
        active_scales: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.feature_layers = tuple(int(layer) for layer in feature_layers)
        self.image_size = int(image_size)
        self.channels = int(channels)
        self.scales = (74, 37, 19)
        requested = tuple(active_scales) if active_scales is not None else self.scales
        if set(requested) != set(self.scales):
            raise ValueError("LateLayerScaleDecoder needs all three scales; use H37OnlyDecoder for H37-only")
        self.nodes = nn.ModuleDict({
            f"l{layer}_s{scale}": LateralNode(in_channels, channels, scale)
            for layer in self.feature_layers for scale in self.scales
        })
        self.mixers = nn.ModuleDict({
            f"s{scale}": build_mixer(mixer, channels, len(self.feature_layers))
            for scale in self.scales
        })
        self.use_cls = bool(use_cls)
        if self.use_cls:
            self.film19_strength = float(film19_strength)
            self.film37_strength = float(film37_strength)
            self.cond_net = nn.Sequential(
                nn.Linear(in_channels, 256), nn.ReLU(inplace=True), nn.Linear(256, 256)
            )
            self.film19 = BoundedFiLM(256, channels)
            self.film37 = BoundedFiLM(256, channels)
        self.fuse37 = fusion_block(channels)
        self.fuse74 = fusion_block(channels)
        self.up = nn.ModuleList(UpsampleBlock(channels) for _ in range(4))
        self.final = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        self.aux = nn.ModuleDict({str(scale): nn.Conv2d(channels, 1, 1) for scale in self.scales})

    def _check_inputs(self, patch_features: Sequence[Tensor], cls_token: Optional[Tensor]) -> None:
        if len(patch_features) != len(self.feature_layers):
            raise ValueError(
                f"decoder expects {len(self.feature_layers)} feature maps, got {len(patch_features)}"
            )
        if cls_token is not None and cls_token.ndim != 2:
            raise ValueError("cls_token must have shape [B, C]")
        if patch_features and any(feature.ndim != 4 for feature in patch_features):
            raise ValueError("patch features must have shape [B, C, H, W]")

    def _mix_scale(self, scale: int, patch_features: Sequence[Tensor]) -> Tuple[Tensor, Tensor]:
        projected = tuple(
            self.nodes[f"l{layer}_s{scale}"](feature)
            for layer, feature in zip(self.feature_layers, patch_features)
        )
        return self.mixers[f"s{scale}"](projected)

    def forward(
        self,
        patch_features: Sequence[Tensor],
        cls_token: Optional[Tensor] = None,
    ) -> DecoderOutput:
        self._check_inputs(patch_features, cls_token)
        if self.use_cls and cls_token is None:
            raise ValueError("cls_token is required when use_cls=True")
        h74, w74 = self._mix_scale(74, patch_features)
        h37, w37 = self._mix_scale(37, patch_features)
        h19, w19 = self._mix_scale(19, patch_features)
        if self.use_cls:
            condition = self.cond_net(cls_token)
            h19 = self.film19(h19, condition, strength=self.film19_strength)
            h37 = self.film37(h37, condition, strength=self.film37_strength)

        # Prototype inference uses the post-FiLM, pre-fusion states.
        exposed = {19: h19, 37: h37, 74: h74}
        aux = {19: self.aux["19"](h19), 37: self.aux["37"](h37), 74: self.aux["74"](h74)}
        h37 = self.fuse37(torch.cat([F.interpolate(h19, size=h37.shape[-2:], mode="bilinear", align_corners=False), h37], dim=1))
        h74 = self.fuse74(torch.cat([F.interpolate(h37, size=h74.shape[-2:], mode="bilinear", align_corners=False), h74], dim=1))
        x = h74
        for block, size in zip(self.up, (148, 296, 592, self.image_size)):
            x = block(x, target_size=(size, size))
        logits = self.final(x)
        return DecoderOutput(
            logits=logits,
            aux=aux,
            weights={19: w19, 37: w37, 74: w74},
            features=exposed,
        )

    def mixer_weights(self) -> Mapping[int, Tensor]:
        return {int(scale): self.mixers[f"s{scale}"].current_weights() for scale in self.scales}


def build_decoder_from_config(config: DecoderConfig, in_channels: int = 1024) -> nn.Module:
    if config.active_scales is not None and tuple(config.active_scales) == (37,):
        from .variants import H37OnlyDecoder

        return H37OnlyDecoder(
            feature_layers=config.feature_layers,
            in_channels=in_channels,
            channels=config.channels,
            image_size=config.image_size,
            mixer=config.mixer,
            use_cls=config.use_cls,
            film19_strength=config.film19_strength,
            film37_strength=config.film37_strength,
        )
    return LateLayerScaleDecoder(
        feature_layers=config.feature_layers,
        in_channels=in_channels,
        channels=config.channels,
        image_size=config.image_size,
        mixer=config.mixer,
        use_cls=config.use_cls,
        film19_strength=config.film19_strength,
        film37_strength=config.film37_strength,
    )
