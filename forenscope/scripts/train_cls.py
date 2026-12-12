"""Train the optional CLS-token adaptation stage."""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

from forenscope.backbones import DinoV2FeatureEncoder
from forenscope.config import ExperimentConfig
from forenscope.data import ImageMaskDataset, load_manifest
from forenscope.engine import ClassificationTrainer
from forenscope.io import JSONLLogger
from forenscope.models import CLSHead


class NoPadDistributedSampler(Sampler):
    def __init__(self, dataset, world_size, rank):
        self.dataset = dataset
        self.world_size = world_size
        self.rank = rank

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        return (len(self.dataset) - self.rank + self.world_size - 1) // self.world_size


def _unwrap(module):
    return module.module if hasattr(module, "module") else module


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_yaml(args.config)
    _seed_everything(config.seed)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    if distributed and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    if config.data.train_manifest is None:
        raise ValueError("data.train_manifest is required for CLS adaptation")
    encoder = DinoV2FeatureEncoder.from_config(config.backbone)
    head = CLSHead(config.backbone.hidden_dim)
    records = load_manifest(config.data.train_manifest)
    dataset = ImageMaskDataset(
        records,
        image_root=config.data.image_root,
        mask_root=config.data.mask_root,
        image_size=config.data.image_size,
        augment=config.data.augment,
    )
    train_sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=config.seed
    ) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=config.data.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=config.data.num_workers,
        pin_memory=str(device).startswith("cuda"),
    )
    val_loader = None
    if config.data.val_manifest:
        val_dataset = ImageMaskDataset(
                load_manifest(config.data.val_manifest), image_root=config.data.image_root,
                mask_root=config.data.mask_root, image_size=config.data.image_size, augment=False,
            )
        val_sampler = NoPadDistributedSampler(val_dataset, world_size, rank) if distributed else None
        val_loader = DataLoader(
            val_dataset, sampler=val_sampler,
            batch_size=config.data.batch_size, shuffle=False,
            num_workers=config.data.num_workers, pin_memory=str(device).startswith("cuda"),
        )
    lora_parameters = [
        parameter for name, parameter in encoder.named_parameters()
        if parameter.requires_grad and name.endswith(("lora_A", "lora_B"))
    ]
    other_encoder_parameters = [
        parameter for name, parameter in encoder.named_parameters()
        if parameter.requires_grad and not name.endswith(("lora_A", "lora_B"))
    ]
    groups = [{"params": head.parameters(), "lr": config.train.cls_head_lr}]
    if lora_parameters:
        groups.append({"params": lora_parameters, "lr": config.train.lora_lr})
    if other_encoder_parameters:
        groups.append({"params": other_encoder_parameters, "lr": config.train.lora_lr})
    optimizer = torch.optim.AdamW(
        groups,
        weight_decay=config.train.weight_decay,
    )
    total_steps = max(config.train.epochs * len(loader), config.train.warmup_steps + 1)

    def lr_lambda(step):
        if step < config.train.warmup_steps:
            return max((step + 1) / config.train.warmup_steps, 1e-3)
        progress = min(
            (step - config.train.warmup_steps)
            / max(total_steps - config.train.warmup_steps, 1),
            1.0,
        )
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    encoder.to(device)
    head.to(device)
    if distributed:
        device_ids = [local_rank] if device.type == "cuda" else None
        encoder = DistributedDataParallel(encoder, device_ids=device_ids, broadcast_buffers=False)
        head = DistributedDataParallel(head, device_ids=device_ids, broadcast_buffers=False)
    trainer = ClassificationTrainer(
        encoder, head, optimizer, device=device, amp=config.train.amp,
        amp_dtype=config.train.amp_dtype, scheduler=scheduler,
        grad_clip=config.train.grad_clip,
    )
    output_dir = Path(config.train.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()
    logger = JSONLLogger(output_dir / "cls_train.jsonl") if rank == 0 else None
    best_auc = float("-inf")
    stale_epochs = 0
    for epoch in range(config.train.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        result = trainer.train_epoch(loader)
        validation = trainer.evaluate(val_loader) if val_loader is not None else None
        record = {"epoch": epoch, "train": {"loss": result.loss, **result.metrics}}
        if validation is not None:
            record["validation"] = {"loss": validation.loss, **validation.metrics}
        if logger is not None:
            logger.log(record)
            print(record)
        score = validation.metrics["auc"] if validation is not None else result.metrics["auc"]
        payload = {
            "stage": "forenscope_cls_adaptation",
            "epoch": epoch,
            "best_auc": max(best_auc, score),
            "encoder_lora": {
                f"encoder.{name}": value.detach().cpu()
                for name, value in _unwrap(encoder).state_dict().items()
                if name.endswith(("lora_A", "lora_B"))
            },
            "cls_head": _unwrap(head).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": asdict(config),
        }
        if rank == 0:
            torch.save(payload, output_dir / "latest_cls.pt")
        if score > best_auc:
            best_auc = score
            stale_epochs = 0
            payload["best_auc"] = best_auc
            if rank == 0:
                torch.save(payload, output_dir / "best_cls.pt")
        else:
            stale_epochs += 1
            if val_loader is not None and stale_epochs >= config.train.patience:
                break
    if distributed:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
