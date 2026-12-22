"""Evaluate a checkpoint on a JSON mapping of named OOD manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from forenscope.backbones import DinoV2FeatureEncoder
from forenscope.config import ExperimentConfig
from forenscope.data import ImageMaskDataset, load_manifest
from forenscope.engine import evaluate_localization
from forenscope.io import load_checkpoint
from forenscope.strategies import REGISTRY, PrototypeBank, build_inference_policy


def _policy(args):
    if args.policy == "direct":
        return build_inference_policy("direct")
    if args.policy == "auxiliary_blend":
        return build_inference_policy("auxiliary_blend", scale=args.policy_scale, alpha=args.policy_alpha)
    if args.policy == "prototype_trim":
        return build_inference_policy(
            "prototype_trim",
            alpha=args.trim_alpha,
            q_positive=args.trim_q_positive,
            q_negative=args.trim_q_negative,
            feature_scale=args.policy_scale,
        )
    if not args.prototype_bank:
        raise ValueError("--prototype-bank is required for prototype_correction")
    payload = torch.load(args.prototype_bank, map_location="cpu", weights_only=False)
    return build_inference_policy(
        "prototype_correction",
        bank=PrototypeBank(payload["positive"], payload["negative"]),
        alpha=args.policy_alpha, feature_scale=args.policy_scale, spatial=True,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifests", required=True, help="JSON object: dataset name -> JSON/JSONL manifest")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--strategy", default="full")
    parser.add_argument("--weights", choices=("live", "ema"), default="ema")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=None)
    parser.add_argument("--policy", choices=("direct", "prototype_correction", "prototype_trim", "auxiliary_blend"), default="direct")
    parser.add_argument("--prototype-bank", default=None)
    parser.add_argument("--policy-alpha", type=float, default=0.1)
    parser.add_argument("--policy-scale", type=int, default=37)
    parser.add_argument("--trim-alpha", type=float, default=8.0)
    parser.add_argument("--trim-q-positive", type=float, default=0.7)
    parser.add_argument("--trim-q-negative", type=float, default=0.3)
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_yaml(args.config)
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    encoder = DinoV2FeatureEncoder.from_config(config.backbone)
    decoder = REGISTRY.build(args.strategy, config.decoder, config.backbone.hidden_dim)
    allowed = ("mixers.",) if args.strategy == "equal_mixer" else ()
    load_checkpoint(
        args.checkpoint, decoder, strict=True, weights=args.weights,
        allowed_mismatch_prefixes=allowed,
    )
    with Path(args.manifests).open("r", encoding="utf-8") as handle:
        manifests = json.load(handle)
    results = {}
    for name, manifest in manifests.items():
        dataset = ImageMaskDataset(
            load_manifest(manifest),
            image_root=config.data.image_root,
            mask_root=config.data.mask_root,
            image_size=config.data.image_size,
            augment=False,
        )
        loader = DataLoader(dataset, batch_size=config.data.batch_size, num_workers=config.data.num_workers)
        results[str(name)] = evaluate_localization(
            encoder, decoder, loader, device=device, policy=_policy(args)
        )
    text = json.dumps(results, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
