"""Segmentation losses used by the decoder-only training loop."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from ..models.decoder import DecoderOutput


def dice_loss(logits: Tensor, target: Tensor, eps: float = 1.0) -> Tensor:
    probabilities = torch.sigmoid(logits)
    probabilities = probabilities.flatten(1)
    target = target.float().flatten(1)
    intersection = (probabilities * target).sum(dim=1)
    denominator = probabilities.sum(dim=1) + target.sum(dim=1)
    return (1.0 - (2.0 * intersection + eps) / (denominator + eps)).mean()


def segmentation_loss(
    logits: Tensor,
    target: Tensor,
    sample_weights: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    bce_per_pixel = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
    bce_per_sample = bce_per_pixel.flatten(1).mean(dim=1)
    probabilities = torch.sigmoid(logits).flatten(1)
    target_flat = target.float().flatten(1)
    intersection = (probabilities * target_flat).sum(dim=1)
    denominator = probabilities.sum(dim=1) + target_flat.sum(dim=1)
    dice_per_sample = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    if sample_weights is not None:
        weights = sample_weights.to(logits).reshape(-1)
        if weights.numel() != bce_per_sample.numel():
            raise ValueError("sample_weights must contain one value per sample")
        # Real samples are down-weighted inside the batch mean;
        # the denominator remains the batch size rather than the sum of weights.
        bce = (bce_per_sample * weights).mean()
        dice = (dice_per_sample * weights).mean()
    else:
        bce = bce_per_sample.mean()
        dice = dice_per_sample.mean()
    return {"bce": bce, "dice": dice, "total": bce + dice}


def forenscope_loss(
    output: DecoderOutput,
    target: Tensor,
    aux_weights: Optional[Mapping[int, float]] = None,
    sample_weights: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    terms = segmentation_loss(output.logits, target, sample_weights)
    total = terms["total"]
    for scale, aux_logits in output.aux.items():
        aux_target = F.interpolate(target.float(), size=aux_logits.shape[-2:], mode="nearest")
        aux_term = segmentation_loss(aux_logits, aux_target, sample_weights)["total"]
        weight = float((aux_weights or {}).get(scale, 0.0))
        terms[f"aux_{scale}"] = aux_term
        total = total + weight * aux_term
    terms["total"] = total
    return terms
