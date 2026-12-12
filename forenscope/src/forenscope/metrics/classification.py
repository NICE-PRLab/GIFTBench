"""Binary image-level metrics for the CLS branch."""

from __future__ import annotations

from typing import Dict

from torch import Tensor

from .localization import binary_auc, binary_f1


def classification_metrics(probabilities: Tensor, labels: Tensor, threshold: float = 0.5) -> Dict[str, float]:
    probabilities = probabilities.detach().float().flatten()
    labels = labels.detach().float().flatten()
    prediction = probabilities >= threshold
    target = labels > 0.5
    accuracy = (prediction == target).float().mean()
    return {
        "accuracy": float(accuracy.item()),
        "auc": binary_auc(probabilities, labels),
        "f1": binary_f1(probabilities, labels, threshold),
    }
