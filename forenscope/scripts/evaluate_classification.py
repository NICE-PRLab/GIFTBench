"""Evaluate the image-level CLS head on manifest datasets."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from forenscope.backbones import DinoV2FeatureEncoder
from forenscope.config import ExperimentConfig
from forenscope.data import ImageMaskDataset, load_manifest
from forenscope.io import load_cls_head
from forenscope.metrics.classification import (
    aggregate_classification_metrics,
    classification_metrics,
)
from forenscope.models import CLSHead


@torch.no_grad()
def evaluate_classification(
    encoder,
    head,
    loader,
    device: str | torch.device = "cuda",
    threshold: float = 0.5,
):
    device = torch.device(device)
    encoder.to(device).eval()
    head.to(device).eval()
    probabilities, labels = [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        features = encoder(images)
        logits = head(features.cls)
        probabilities.append(torch.sigmoid(logits).detach().cpu())
        labels.append(batch["label"].detach().cpu())
    if not probabilities:
        return {
            "accuracy": float("nan"),
            "auc": float("nan"),
            "f1": float("nan"),
            "n_fake": 0,
            "n_real": 0,
        }
    probs = torch.cat(probabilities).float()
    labs = torch.cat(labels).float()
    metrics = classification_metrics(probs, labs, threshold=threshold)
    metrics["n_fake"] = int((labs > 0.5).sum())
    metrics["n_real"] = int((labs <= 0.5).sum())
    return metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--manifests", required=True,
        help="JSON object: dataset name -> JSON/JSONL manifest",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="encoder checkpoint containing cls_head (defaults to backbone.checkpoint)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    config = ExperimentConfig.from_yaml(args.config)
    checkpoint = args.checkpoint or config.backbone.checkpoint
    if not checkpoint:
        raise ValueError("an encoder checkpoint is required via --checkpoint or backbone.checkpoint")
    backbone_config = replace(config.backbone, checkpoint=checkpoint)
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    encoder = DinoV2FeatureEncoder.from_config(backbone_config)
    head = CLSHead(config.backbone.hidden_dim)
    load_cls_head(checkpoint, head, strict=True)
    head.to(device).eval()

    with Path(args.manifests).open("r", encoding="utf-8") as handle:
        manifests = json.load(handle)
    batch_size = args.batch_size or config.data.batch_size
    num_workers = args.num_workers if args.num_workers is not None else config.data.num_workers
    results = {}
    for name, manifest in manifests.items():
        dataset = ImageMaskDataset(
            load_manifest(manifest),
            image_root=config.data.image_root,
            mask_root=config.data.mask_root,
            image_size=config.data.image_size,
            augment=False,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )
        results[str(name)] = evaluate_classification(
            encoder, head, loader, device=device, threshold=args.threshold
        )
    payload = {
        "datasets": results,
        "average": aggregate_classification_metrics(results),
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
