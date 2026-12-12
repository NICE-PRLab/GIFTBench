"""Inference policies kept separate from the trained decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Protocol

import torch
from torch import Tensor
from torch.nn import functional as F


class InferencePolicy(Protocol):
    name: str

    def __call__(
        self,
        logits: Tensor,
        cls_token: Optional[Tensor] = None,
        features: Optional[Mapping[int, Tensor]] = None,
        aux: Optional[Mapping[int, Tensor]] = None,
    ) -> Tensor:
        ...


class DirectPolicy:
    name = "direct"

    def __call__(self, logits: Tensor, cls_token: Optional[Tensor] = None, **kwargs) -> Tensor:
        return logits


@dataclass
class PrototypeBank:
    """Image-level positive and negative prototypes in encoder feature space."""

    positive: Tensor
    negative: Tensor

    def normalized(self) -> "PrototypeBank":
        return PrototypeBank(F.normalize(self.positive, dim=-1), F.normalize(self.negative, dim=-1))


@dataclass
class PrototypeCorrectionPolicy:
    """A small, explicit prototype-guided logit correction.

    This generic policy is deliberately not baked into the decoder.  Projects
    that use a more elaborate prototype/refinement rule can implement the same
    callable interface without changing training code.
    """

    bank: PrototypeBank
    alpha: float = 0.1
    feature_scale: int = 37
    spatial: bool = True
    name: str = "prototype_correction"

    def __post_init__(self) -> None:
        self.bank = self.bank.normalized()

    def __call__(
        self,
        logits: Tensor,
        cls_token: Optional[Tensor] = None,
        features: Optional[Mapping[int, Tensor]] = None,
        aux: Optional[Mapping[int, Tensor]] = None,
    ) -> Tensor:
        if self.spatial and features is not None and self.feature_scale in features:
            feature = features[self.feature_scale]
            positive = F.normalize(self.bank.positive.to(feature), dim=0).view(1, -1, 1, 1)
            negative = F.normalize(self.bank.negative.to(feature), dim=0).view(1, -1, 1, 1)
            normalized = F.normalize(feature, dim=1)
            margin = (normalized * positive).sum(dim=1, keepdim=True)
            margin = margin - (normalized * negative).sum(dim=1, keepdim=True)
            margin = F.interpolate(margin, size=logits.shape[-2:], mode="bilinear", align_corners=False)
            return logits + float(self.alpha) * torch.tanh(margin)
        if cls_token is None:
            raise ValueError("PrototypeCorrectionPolicy requires cls_token or the configured feature scale")
        token = F.normalize(cls_token, dim=-1)
        positive = token @ self.bank.positive.to(token)
        negative = token @ self.bank.negative.to(token)
        correction = torch.tanh(positive - negative) * float(self.alpha)
        return logits + correction[:, None, None, None]


@dataclass
class AuxiliaryBlendPolicy:
    """Blend final logits with one exposed auxiliary head at inference time."""

    scale: int = 37
    alpha: float = 0.3
    name: str = "auxiliary_blend"

    def __call__(
        self,
        logits: Tensor,
        cls_token: Optional[Tensor] = None,
        features: Optional[Mapping[int, Tensor]] = None,
        aux: Optional[Mapping[int, Tensor]] = None,
    ) -> Tensor:
        if aux is None or self.scale not in aux:
            raise ValueError(f"auxiliary output H{self.scale} is required")
        auxiliary = F.interpolate(aux[self.scale], size=logits.shape[-2:], mode="bilinear", align_corners=False)
        alpha = float(self.alpha)
        return (1.0 - alpha) * logits + alpha * auxiliary


def build_inference_policy(name: str = "direct", **kwargs) -> InferencePolicy:
    key = name.lower()
    if key == "direct":
        return DirectPolicy()
    if key in {"aux", "auxiliary_blend"}:
        return AuxiliaryBlendPolicy(**kwargs)
    if key in {"prototype", "prototype_correction"}:
        return PrototypeCorrectionPolicy(**kwargs)
    raise ValueError(f"unknown inference policy: {name}")
