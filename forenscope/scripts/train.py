"""Train a registered decoder strategy from a manifest-driven config."""

from __future__ import annotations

import argparse
import random
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader

from forenscope.backbones import DinoV2FeatureEncoder
from forenscope.config import ExperimentConfig
from forenscope.data import EpochManifestDataset, ImageMaskDataset, load_manifest
from forenscope.engine import DecoderTrainer, ModelEMA
from forenscope.io import JSONLLogger, load_checkpoint
from forenscope.strategies import REGISTRY


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--strategy", default="full")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_yaml(args.config)
    _seed_everything(config.seed)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    if distributed and torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    if config.data.train_manifest is None:
        raise ValueError("data.train_manifest is required for training")
    encoder = DinoV2FeatureEncoder.from_config(config.backbone)
    decoder = REGISTRY.build(args.strategy, config.decoder, config.backbone.hidden_dim)
    records = load_manifest(config.data.train_manifest)
    dataset_kwargs = {
        "image_root": config.data.image_root,
        "mask_root": config.data.mask_root,
        "image_size": config.data.image_size,
        "augment": config.data.augment,
    }
    if config.data.epoch_index_dir:
        dataset = EpochManifestDataset(records, config.data.epoch_index_dir, **dataset_kwargs)
        dataset.set_epoch(0)
    else:
        dataset = ImageMaskDataset(records, **dataset_kwargs)
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=config.data.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=config.data.num_workers,
        pin_memory=str(device).startswith("cuda"),
        drop_last=config.data.drop_last,
    )
    decoder.to(device)
    if distributed:
        decoder = DistributedDataParallel(
            decoder,
            device_ids=[local_rank] if device.type == "cuda" else None,
        )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in decoder.parameters() if parameter.requires_grad),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
    )
    total_steps = max(config.train.epochs * len(loader), config.train.warmup_steps + 1)

    def lr_lambda(step: int) -> float:
        if step < config.train.warmup_steps:
            return max((step + 1) / config.train.warmup_steps, 1e-3)
        progress = min(
            (step - config.train.warmup_steps)
            / max(total_steps - config.train.warmup_steps, 1),
            1.0,
        )
        floor = config.train.min_lr / config.train.lr
        return floor + 0.5 * (1.0 - floor) * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    ema = ModelEMA(decoder, config.train.ema_decay) if config.train.ema_decay is not None else None
    val_loader = None
    if config.data.val_manifest:
        val_records = load_manifest(config.data.val_manifest)
        val_dataset = ImageMaskDataset(
            val_records,
            image_root=config.data.image_root,
            mask_root=config.data.mask_root,
            image_size=config.data.image_size,
            augment=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.data.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=device.type == "cuda",
        )
    trainer = DecoderTrainer(
        encoder,
        decoder,
        optimizer,
        config.decoder,
        config.train,
        device=device,
        ema=ema,
        scheduler=scheduler,
        real_weight=config.data.real_weight,
    )
    start_epoch = 0
    if config.train.resume:
        state = load_checkpoint(
            config.train.resume,
            decoder,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=trainer._scaler,
            ema=ema,
            strict=True,
            weights="live",
        )
        start_epoch = int(state.get("epoch", -1)) + 1
    logger = JSONLLogger(Path(config.train.output_dir) / "train.jsonl") if not distributed or local_rank == 0 else None
    if logger is not None:
        import yaml

        output_dir = Path(config.train.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(asdict(config), handle, sort_keys=False)
        (output_dir / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")
    for result in trainer.fit(loader, val_loader, start_epoch=start_epoch):
        if logger is not None:
            record = {"epoch": result.epoch, "loss": result.loss, "seconds": result.seconds}
            if result.val_live is not None:
                record["val_live"] = result.val_live
            if result.val_ema is not None:
                record["val_ema"] = result.val_ema
            logger.log(record)
            print(f"epoch={result.epoch:04d} loss={result.loss:.6f} seconds={result.seconds:.1f} "
                  f"val_live={result.val_live} val_ema={result.val_ema}")
    if distributed:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
