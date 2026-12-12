"""Optional CLS-token encoder-adaptation trainer."""

from __future__ import annotations

from dataclasses import dataclass
import contextlib
from typing import Dict, Iterable

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from ..metrics.classification import classification_metrics


@dataclass
class ClassificationEpoch:
    loss: float
    metrics: Dict[str, float]


class ClassificationTrainer:
    """Train an encoder and CLS head using manifest labels.

    The standard path runs this stage separately, saves the adapted
    encoder, then freezes it during decoder training.  LoRA injection, when
    desired, is performed by ``forenscope.backbones.inject_lora`` before this
    trainer is constructed.
    """

    def __init__(
        self,
        encoder: nn.Module,
        head: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str | torch.device = "cuda",
        amp: bool = True,
        amp_dtype: str = "bfloat16",
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_clip: float | None = 1.0,
    ) -> None:
        self.encoder = encoder.to(device)
        self.head = head.to(device)
        self.optimizer = optimizer
        self.device = torch.device(device)
        self.amp = bool(amp)
        self.amp_dtype = amp_dtype
        self.scheduler = scheduler
        self.grad_clip = grad_clip

    def _autocast(self):
        if self.device.type != "cuda":
            return contextlib.nullcontext()
        dtype = torch.bfloat16 if self.amp_dtype.lower() in {"bfloat16", "bf16"} else torch.float16
        return torch.autocast("cuda", dtype=dtype, enabled=self.amp)

    def _set_encoder_adapter_mode(self) -> None:
        # Keep the frozen DINO backbone deterministic while enabling LoRA dropout.
        self.encoder.eval()
        for module in self.encoder.modules():
            if module.__class__.__name__ == "LoRALinear":
                module.dropout.train()

    def _aggregate(self, total, batches, probabilities, labels):
        probabilities = torch.cat(probabilities)
        labels = torch.cat(labels)
        if not (dist.is_available() and dist.is_initialized()):
            return total, batches, probabilities, labels
        totals = torch.tensor([total, batches], dtype=torch.float64, device=self.device)
        dist.all_reduce(totals)
        parts = [None] * dist.get_world_size()
        dist.all_gather_object(parts, (probabilities, labels))
        probabilities = torch.cat([part[0] for part in parts])
        labels = torch.cat([part[1] for part in parts])
        return float(totals[0].cpu()), int(totals[1].cpu()), probabilities, labels

    def train_epoch(self, loader: Iterable[Dict[str, object]]) -> ClassificationEpoch:
        self._set_encoder_adapter_mode()
        self.head.train()
        total = 0.0
        batches = 0
        probabilities = []
        labels = []
        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            target = batch["label"].to(self.device, non_blocking=True).float()
            self.optimizer.zero_grad(set_to_none=True)
            if (target < 0).any():
                raise ValueError("classification manifests require binary labels")
            with self._autocast():
                features = self.encoder(images)
                logits = self.head(features.cls)
                loss = F.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            if self.grad_clip is not None:
                parameters = list(self.encoder.parameters()) + list(self.head.parameters())
                nn.utils.clip_grad_norm_(parameters, self.grad_clip)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            total += float(loss.detach().cpu())
            batches += 1
            probabilities.append(torch.sigmoid(logits.detach()).cpu())
            labels.append(target.detach().cpu())
        if not probabilities:
            return ClassificationEpoch(float("nan"), {})
        total, batches, probabilities, labels = self._aggregate(
            total, batches, probabilities, labels
        )
        metrics = classification_metrics(probabilities, labels)
        return ClassificationEpoch(total / batches, metrics)

    @torch.no_grad()
    def evaluate(self, loader: Iterable[Dict[str, object]]) -> ClassificationEpoch:
        self.encoder.eval()
        self.head.eval()
        total = 0.0
        probabilities, labels = [], []
        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            target = batch["label"].to(self.device, non_blocking=True).float()
            with self._autocast():
                logits = self.head(self.encoder(images).cls)
                loss = F.binary_cross_entropy_with_logits(logits, target)
            total += float(loss.cpu())
            probabilities.append(torch.sigmoid(logits.float()).cpu())
            labels.append(target.cpu())
        if not probabilities:
            return ClassificationEpoch(float("nan"), {})
        total, batches, probabilities, labels = self._aggregate(
            total, len(probabilities), probabilities, labels
        )
        return ClassificationEpoch(total / batches, classification_metrics(probabilities, labels))
