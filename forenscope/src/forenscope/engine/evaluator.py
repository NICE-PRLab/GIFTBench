"""Model-agnostic prediction and metric collection."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Optional

import torch
from torch import nn

from ..backbones import select_patch_features
from ..metrics.localization import aggregate_localization_metrics
from ..strategies.inference import DirectPolicy, InferencePolicy


@torch.no_grad()
def evaluate_localization(
    encoder: nn.Module,
    decoder: nn.Module,
    loader: Iterable[Dict[str, object]],
    device: str | torch.device = "cuda",
    policy: Optional[InferencePolicy] = None,
) -> Dict[str, float]:
    device = torch.device(device)
    encoder.to(device).eval()
    decoder.to(device).eval()
    policy = policy or DirectPolicy()
    metric_sums = defaultdict(float)
    metric_counts = defaultdict(int)
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        features = encoder(images)
        decoder_model = decoder.module if hasattr(decoder, "module") else decoder
        layers = getattr(decoder_model, "feature_layers", features.layers)
        output = decoder(select_patch_features(features, layers), features.cls)
        logits = policy(output.logits, features.cls, features=output.features, aux=output.aux)
        batch_metrics = aggregate_localization_metrics(
            torch.sigmoid(logits).detach().cpu(), batch["mask"].detach().cpu()
        )
        for key in ("pixel_auc", "pixel_f1", "pixel_iou"):
            if batch_metrics[key] == batch_metrics[key]:
                count = int(batch_metrics["n_fake"])
                metric_sums[key] += batch_metrics[key] * count
                metric_counts[key] += count
        if batch_metrics["real_pred_area"] == batch_metrics["real_pred_area"]:
            count = int(batch_metrics["n_real"])
            metric_sums["real_pred_area"] += batch_metrics["real_pred_area"] * count
            metric_counts["real_pred_area"] += count
    if not metric_counts:
        return {"pixel_auc": float("nan"), "pixel_f1": float("nan"), "pixel_iou": float("nan")}
    return {
        key: metric_sums[key] / metric_counts[key] if metric_counts[key] else float("nan")
        for key in ("pixel_auc", "pixel_f1", "pixel_iou", "real_pred_area")
    } | {"n_fake": metric_counts["pixel_f1"], "n_real": metric_counts["real_pred_area"]}


@torch.no_grad()
def evaluate_localization_by_domain(
    encoder: nn.Module,
    decoder: nn.Module,
    loader: Iterable[Dict[str, object]],
    device: str | torch.device = "cuda",
    policy: Optional[InferencePolicy] = None,
) -> Dict[str, Dict[str, float]]:
    """Return separate metrics for every manifest ``domain`` value."""

    device = torch.device(device)
    encoder.to(device).eval()
    decoder.to(device).eval()
    policy = policy or DirectPolicy()
    sums = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(lambda: defaultdict(int))
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        features = encoder(images)
        decoder_model = decoder.module if hasattr(decoder, "module") else decoder
        layers = getattr(decoder_model, "feature_layers", features.layers)
        output = decoder(select_patch_features(features, layers), features.cls)
        logits = policy(output.logits, features.cls, features=output.features, aux=output.aux)
        domains = batch.get("domain", ["unknown"] * logits.shape[0])
        if isinstance(domains, str):
            domains = [domains] * logits.shape[0]
        probabilities = torch.sigmoid(logits).detach().cpu()
        batch_targets = batch["mask"].detach().cpu()
        for index, domain in enumerate(domains):
            key = str(domain)
            metrics = aggregate_localization_metrics(
                probabilities[index : index + 1], batch_targets[index : index + 1]
            )
            for metric in ("pixel_auc", "pixel_f1", "pixel_iou"):
                if metrics[metric] == metrics[metric]:
                    sums[key][metric] += metrics[metric]
                    counts[key][metric] += 1
            if metrics["real_pred_area"] == metrics["real_pred_area"]:
                sums[key]["real_pred_area"] += metrics["real_pred_area"]
                counts[key]["real_pred_area"] += 1
    result = {}
    for domain in sorted(sums):
        result[domain] = {
            metric: sums[domain][metric] / counts[domain][metric]
            if counts[domain][metric] else float("nan")
            for metric in ("pixel_auc", "pixel_f1", "pixel_iou", "real_pred_area")
        }
        result[domain]["n_fake"] = counts[domain]["pixel_f1"]
        result[domain]["n_real"] = counts[domain]["real_pred_area"]
    return result
