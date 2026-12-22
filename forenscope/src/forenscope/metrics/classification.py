"""Binary image-level metrics for the CLS branch."""

from __future__ import annotations

from typing import Dict, Sequence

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


def aggregate_classification_metrics(
    results: Dict[str, Dict[str, float]],
    keys: Sequence[str] = ("accuracy", "auc", "f1"),
) -> Dict[str, float]:
    """Average per-dataset metrics over datasets that contain both classes."""
    valid = [
        row for row in results.values()
        if row.get("n_fake", 0) > 0
        and row.get("n_real", 0) > 0
        and row.get("auc") == row.get("auc")
    ]
    average = {
        key: float(sum(float(row[key]) for row in valid) / len(valid))
        if valid else float("nan")
        for key in keys
    }
    average["n_datasets"] = len(valid)
    return average
