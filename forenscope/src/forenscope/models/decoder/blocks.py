"""Reusable convolutional blocks for the ForenScope decoder."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _group_norm(channels: int, groups: int = 8) -> nn.GroupNorm:
    groups = min(groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
            _group_norm(out_channels),
            nn.GELU(),
        )


def _downsample_layers(channels: int) -> list[nn.Module]:
    return [
        nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, groups=channels),
        nn.Conv2d(channels, channels, kernel_size=1),
        _group_norm(channels),
        nn.GELU(),
    ]


class LateralNode(nn.Module):
    """Map a 74x74 patch feature to one of H74/H37/H19."""

    def __init__(self, in_channels: int = 1024, out_channels: int = 128, scale: int = 74) -> None:
        super().__init__()
        if scale not in {19, 37, 74}:
            raise ValueError("scale must be one of 19, 37, or 74")
        self.scale = scale
        self.proj = ConvNormAct(in_channels, out_channels, kernel_size=1)
        if scale == 74:
            self.down = nn.Identity()
        elif scale == 37:
            self.down = nn.Sequential(*_downsample_layers(out_channels))
        else:
            self.down = nn.Sequential(*_downsample_layers(out_channels), *_downsample_layers(out_channels))

    def forward(self, feature: Tensor) -> Tensor:
        return self.down(self.proj(feature))


class BoundedFiLM(nn.Module):
    """Bounded CLS conditioning used at H19 and H37."""

    def __init__(
        self,
        cond_dim: int = 256,
        channels: int = 128,
    ) -> None:
        super().__init__()
        self.gamma = nn.Linear(cond_dim, channels)
        self.beta = nn.Linear(cond_dim, channels)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, feature: Tensor, condition: Tensor, strength: float = 1.0) -> Tensor:
        gamma = torch.tanh(self.gamma(condition)).unsqueeze(-1).unsqueeze(-1)
        beta = torch.tanh(self.beta(condition)).unsqueeze(-1).unsqueeze(-1)
        return feature + float(strength) * (gamma * feature + beta)


class UpsampleBlock(nn.Sequential):
    def __init__(self, channels: int = 128) -> None:
        super().__init__(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            _group_norm(channels),
            nn.GELU(),
        )

    def forward(self, inputs: Tensor, target_size: Optional[tuple[int, int]] = None) -> Tensor:
        if target_size is None:
            inputs = F.interpolate(inputs, scale_factor=2.0, mode="bilinear", align_corners=False)
        else:
            inputs = F.interpolate(inputs, size=target_size, mode="bilinear", align_corners=False)
        return super().forward(inputs)


def fusion_block(channels: int = 128) -> nn.Sequential:
    """The two-convolution fusion block with checkpoint-compatible keys."""

    return nn.Sequential(
        nn.Conv2d(2 * channels, channels, kernel_size=1),
        _group_norm(channels),
        nn.GELU(),
        nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        _group_norm(channels),
        nn.GELU(),
    )
