"""Dependency-light pixel localization metrics."""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor


def binary_auc(scores: Tensor, targets: Tensor) -> float:
    scores = scores.detach().float().flatten()
    targets = (targets.detach().float().flatten() > 0.5)
    positives = int(targets.sum())
    negatives = int((~targets).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = torch.argsort(scores, stable=True)
    sorted_scores = scores[order]
    sorted_targets = targets[order].to(torch.float64)
    _, inverse, counts = torch.unique_consecutive(
        sorted_scores, return_inverse=True, return_counts=True
    )
    group_positives = torch.zeros(len(counts), dtype=torch.float64)
    group_positives.scatter_add_(0, inverse.cpu(), sorted_targets.cpu())
    group_negatives = counts.to(torch.float64).cpu() - group_positives
    negatives_before = torch.cumsum(group_negatives, dim=0) - group_negatives
    wins = (group_positives * (negatives_before + 0.5 * group_negatives)).sum()
    return float(wins / (positives * negatives))


def binary_f1(scores: Tensor, targets: Tensor, threshold: float = 0.5) -> float:
    prediction = scores >= threshold
    target = targets > 0.5
    tp = (prediction & target).sum().float()
    fp = (prediction & ~target).sum().float()
    fn = (~prediction & target).sum().float()
    return float((2 * tp / (2 * tp + fp + fn).clamp_min(1e-8)).item())


def binary_iou(scores: Tensor, targets: Tensor, threshold: float = 0.5) -> float:
    prediction = scores >= threshold
    target = targets > 0.5
    intersection = (prediction & target).sum().float()
    union = (prediction | target).sum().float()
    return float((intersection / union.clamp_min(1.0)).item())


def aggregate_localization_metrics(scores: Tensor, targets: Tensor, threshold: float = 0.5) -> Dict[str, float]:
    if scores.ndim < 2 or targets.ndim < 2 or scores.shape[0] != targets.shape[0]:
        raise ValueError("scores and targets must have matching batch dimensions")
    fake_rows = []
    real_areas = []
    for score, target in zip(scores, targets):
        if (target > 0.5).any():
            fake_rows.append({
                "pixel_auc": binary_auc(score, target),
                "pixel_f1": binary_f1(score, target, threshold),
                "pixel_iou": binary_iou(score, target, threshold),
            })
        else:
            real_areas.append(float((score >= threshold).float().mean()))
    result = {}
    for key in ("pixel_auc", "pixel_f1", "pixel_iou"):
        values = [row[key] for row in fake_rows if row[key] == row[key]]
        result[key] = float(sum(values) / len(values)) if values else float("nan")
    result["real_pred_area"] = (
        float(sum(real_areas) / len(real_areas)) if real_areas else float("nan")
    )
    result["n_fake"] = len(fake_rows)
    result["n_real"] = len(real_areas)
    return result
