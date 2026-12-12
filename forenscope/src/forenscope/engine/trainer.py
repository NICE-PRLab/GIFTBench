"""A small decoder-only trainer that accepts any compatible feature encoder."""

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional

import torch
import torch.distributed as dist
from torch import Tensor, nn

from ..backbones import select_patch_features
from ..config import DecoderConfig, TrainConfig
from ..io.checkpoints import save_checkpoint
from ..models.decoder import DecoderOutput
from .ema import ModelEMA
from .losses import forenscope_loss
from ..metrics.localization import aggregate_localization_metrics


@dataclass
class EpochResult:
    epoch: int
    loss: float
    seconds: float
    val_live: Optional[Dict[str, float]] = None
    val_ema: Optional[Dict[str, float]] = None


class _NoOpScaler:
    """GradScaler-compatible identity used for CPU/bfloat16 training."""

    def scale(self, value: Tensor) -> Tensor:
        return value

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        return None

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        return None

    def state_dict(self) -> Dict[str, object]:
        return {}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        return None


class DecoderTrainer:
    """Train only the decoder while treating the encoder as a feature service."""

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        optimizer: torch.optim.Optimizer,
        decoder_config: DecoderConfig,
        train_config: TrainConfig,
        device: str | torch.device = "cuda",
        ema: Optional[ModelEMA] = None,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        real_weight: float = 0.3,
    ) -> None:
        self.encoder = encoder
        self.decoder = decoder
        self.optimizer = optimizer
        self.decoder_config = decoder_config
        self.train_config = train_config
        self.device = torch.device(device)
        self.ema = ema
        self.scheduler = scheduler
        self.real_weight = float(real_weight)
        self.decoder.to(self.device)
        self.encoder.to(self.device)
        scaler_enabled = (
            train_config.amp
            and self.device.type == "cuda"
            and train_config.amp_dtype.lower() in {"float16", "fp16"}
        )
        if not scaler_enabled:
            self._scaler = _NoOpScaler()
        elif hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            try:
                self._scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
            except TypeError:  # older torch releases
                self._scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
        else:  # pragma: no cover - compatibility with old torch
            self._scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    @staticmethod
    def _is_distributed() -> bool:
        return dist.is_available() and dist.is_initialized()

    @staticmethod
    def _is_main_process() -> bool:
        return int(os.environ.get("RANK", "0")) == 0

    def _autocast(self):
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if self.train_config.amp_dtype.lower() in {"bfloat16", "bf16"} else torch.float16
            return torch.autocast(device_type="cuda", dtype=dtype, enabled=self.train_config.amp)
        return contextlib.nullcontext()

    def _forward(self, batch: Dict[str, object]) -> DecoderOutput:
        images = batch["image"].to(self.device, non_blocking=True)
        with torch.no_grad():
            features = self.encoder(images)
        decoder_model = self.decoder.module if hasattr(self.decoder, "module") else self.decoder
        layers = getattr(decoder_model, "feature_layers", features.layers)
        return self.decoder(select_patch_features(features, layers), features.cls)

    def _sample_weights(self, batch: Dict[str, object]) -> Optional[Tensor]:
        # A manifest may provide a per-sample ``real_weight`` field in a
        # custom collator.  If it does not, every sample has unit weight.
        values = batch.get("sample_weight")
        if values is None:
            labels = batch.get("label")
            if labels is None:
                return None
            labels = labels.to(self.device) if isinstance(labels, Tensor) else torch.as_tensor(labels, device=self.device)
            labels = labels.reshape(-1).float()
            return torch.where(labels > 0.5, torch.ones_like(labels), torch.full_like(labels, self.real_weight))
        if isinstance(values, Tensor):
            return values.to(self.device)
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def train_epoch(self, loader: Iterable[Dict[str, object]], epoch: int) -> EpochResult:
        self.decoder.train()
        sampler = getattr(loader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        started = time.perf_counter()
        total_loss = 0.0
        batches = 0
        for batch in loader:
            target = batch["mask"].to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                output = self._forward(batch)
                terms = forenscope_loss(
                    output,
                    target,
                    aux_weights=self.decoder_config.aux_weights,
                    sample_weights=self._sample_weights(batch),
                )
                loss = terms["total"]
            self._scaler.scale(loss).backward()
            if self.train_config.grad_clip is not None:
                self._scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.decoder.parameters(), self.train_config.grad_clip)
            self._scaler.step(self.optimizer)
            self._scaler.update()
            if self.scheduler is not None:
                self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.decoder)
            total_loss += float(loss.detach().cpu())
            batches += 1
        if self._is_distributed():
            reduced = torch.tensor([total_loss, float(batches)], device=self.device)
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            total_loss, batches = float(reduced[0].cpu()), int(reduced[1].cpu())
        return EpochResult(epoch, total_loss / max(1, batches), time.perf_counter() - started)

    @torch.no_grad()
    def validate(self, loader: Iterable[Dict[str, object]], use_ema: bool = False) -> Dict[str, float]:
        model = self.ema.shadow if use_ema and self.ema is not None else self.decoder
        was_training = model.training
        model.eval()
        total_loss = 0.0
        batches = 0
        metric_sums = {"pixel_f1": 0.0, "pixel_iou": 0.0}
        fake_count = 0
        for batch in loader:
            target = batch["mask"].to(self.device, non_blocking=True)
            images = batch["image"].to(self.device, non_blocking=True)
            with self._autocast():
                features = self.encoder(images)
                layers = getattr(model, "feature_layers", features.layers)
                output = model(select_patch_features(features, layers), features.cls)
                terms = forenscope_loss(
                    output,
                    target,
                    self.decoder_config.aux_weights,
                    sample_weights=self._sample_weights(batch),
                )
            total_loss += float(terms["total"].detach().cpu())
            batches += 1
            metrics = aggregate_localization_metrics(
                torch.sigmoid(output.logits).detach().cpu(), target.detach().cpu()
            )
            count = int(metrics["n_fake"])
            if count:
                metric_sums["pixel_f1"] += metrics["pixel_f1"] * count
                metric_sums["pixel_iou"] += metrics["pixel_iou"] * count
                fake_count += count
        model.train(was_training)
        return {
            "loss": total_loss / max(1, batches),
            "f1": metric_sums["pixel_f1"] / fake_count if fake_count else float("nan"),
            "iou": metric_sums["pixel_iou"] / fake_count if fake_count else float("nan"),
        }

    def fit(
        self,
        train_loader: Iterable[Dict[str, object]],
        val_loader: Optional[Iterable] = None,
        start_epoch: int = 0,
    ) -> Iterator[EpochResult]:
        best_live = float("-inf")
        best_ema = float("-inf")
        for epoch in range(start_epoch, self.train_config.epochs):
            dataset = getattr(train_loader, "dataset", None)
            if dataset is not None and hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)
            result = self.train_epoch(train_loader, epoch)
            if val_loader is not None and self._is_main_process():
                result.val_live = self.validate(val_loader, use_ema=False)
                if self.ema is not None:
                    result.val_ema = self.validate(val_loader, use_ema=True)
            if self._is_main_process():
                output_dir = Path(self.train_config.output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                save_checkpoint(
                    output_dir / f"epoch_{epoch:04d}.pt",
                    model=self.decoder,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self._scaler,
                    epoch=epoch,
                    ema=self.ema,
                )
                save_checkpoint(
                    output_dir / "latest.pt", model=self.decoder, optimizer=self.optimizer,
                    scheduler=self.scheduler, scaler=self._scaler, epoch=epoch, ema=self.ema,
                )
                if result.val_live is not None and result.val_live["f1"] > best_live:
                    best_live = result.val_live["f1"]
                    save_checkpoint(
                        output_dir / "best_live.pt", model=self.decoder, epoch=epoch, ema=self.ema,
                        extra={"best_live_f1": best_live},
                    )
                if result.val_ema is not None and result.val_ema["f1"] > best_ema:
                    best_ema = result.val_ema["f1"]
                    save_checkpoint(
                        output_dir / "best_ema.pt", model=self.decoder, epoch=epoch, ema=self.ema,
                        extra={"best_ema_f1": best_ema},
                    )
            if self._is_distributed():
                dist.barrier()
            yield result
