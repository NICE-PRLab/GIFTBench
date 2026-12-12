"""DINOv2 feature extraction without experiment-specific paths."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn

from ..config import BackboneConfig
from .lora import inject_dinov2_lora
from .protocols import FeatureBatch


class DinoV2FeatureEncoder(nn.Module):
    """Expose intermediate DINOv2 patch features and the final CLS token.

    DINOv2-reg exposes one CLS token, four register tokens, and then the patch
    tokens.  The leading register tokens are removed before reshaping the
    patch sequence to a square map.  Intermediate features are taken
    immediately after the requested transformer blocks, matching the
    corrected DINOv2 encoder.
    """

    def __init__(
        self,
        backbone: nn.Module,
        target_layers: Sequence[int] = (8, 11, 14, 17),
        register_tokens: int = 4,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.target_layers = tuple(int(layer) for layer in target_layers)
        self.register_tokens = int(register_tokens)
        self._frozen = bool(freeze)
        if not self.target_layers:
            raise ValueError("target_layers must not be empty")
        if tuple(sorted(self.target_layers)) != self.target_layers:
            raise ValueError("target_layers must be sorted")
        if self.register_tokens < 0:
            raise ValueError("register_tokens cannot be negative")
        if freeze:
            self.freeze()

    @classmethod
    def from_config(cls, config: BackboneConfig) -> "DinoV2FeatureEncoder":
        if not config.hub_path:
            raise ValueError("backbone.hub_path is required to load DINOv2")
        backbone = torch.hub.load(
            config.hub_path,
            config.model_name,
            source="local",
            pretrained=True,
        )
        encoder = cls(
            backbone=backbone,
            target_layers=config.target_layers,
            register_tokens=config.register_tokens,
            freeze=False,
        )
        if config.lora_rank is not None:
            inject_dinov2_lora(
                encoder,
                rank=config.lora_rank,
                alpha=config.lora_alpha,
                dropout=config.lora_dropout,
                blocks=config.lora_blocks,
                targets=config.lora_targets,
            )
        if config.checkpoint:
            encoder.load_adapted_checkpoint(config.checkpoint)
        if config.freeze:
            encoder.freeze()
        return encoder

    def freeze(self) -> None:
        self._frozen = True
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "DinoV2FeatureEncoder":
        # A frozen backbone must also remain in eval mode so dropout and
        # stochastic depth cannot change the extracted features.
        super().train(False if getattr(self, "_frozen", False) else mode)
        return self

    def load_adapted_checkpoint(self, checkpoint: str | Path) -> None:
        # Experiment checkpoints include metadata such as NumPy scalars and
        # pathlib objects, so PyTorch 2.6's weights-only default is insufficient.
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            for key in ("state_dict", "model", "encoder", "encoder_lora", "lora_state"):
                if key in payload and isinstance(payload[key], dict):
                    payload = payload[key]
                    break
        if not isinstance(payload, dict):
            raise TypeError("encoder checkpoint must contain a state dict")
        state = {}
        for key, value in payload.items():
            clean_key = key
            while clean_key.startswith("module."):
                clean_key = clean_key[len("module.") :]
            if clean_key.startswith("encoder."):
                clean_key = clean_key[len("encoder.") :]
            if clean_key.startswith("backbone."):
                clean_key = clean_key[len("backbone.") :]
            state[clean_key] = value
        missing, unexpected = self.backbone.load_state_dict(state, strict=False)
        adapted = tuple(name for name in self.backbone.state_dict() if name.endswith(("lora_A", "lora_B")))
        missing_adapted = [name for name in adapted if name in missing]
        if missing_adapted or unexpected:
            raise RuntimeError(
                "adapted encoder checkpoint is incompatible: "
                f"missing adapted keys={missing_adapted[:8]} unexpected={unexpected[:8]}"
            )
        adapter_only = bool(state) and all(
            name.endswith(("lora_A", "lora_B")) for name in state
        )
        if missing and not adapter_only:
            # A checkpoint may intentionally contain only adapted parameters;
            # loading remains valid, but make the mismatch visible to callers.
            import warnings

            warnings.warn(f"DINOv2 checkpoint missing {len(missing)} parameters")
        # Freezing is controlled by BackboneConfig.freeze, not by loading.

    def _prepare_tokens(self, images: Tensor) -> Tensor:
        prepare = getattr(self.backbone, "prepare_tokens_with_masks", None)
        if prepare is None:
            raise AttributeError(
                "The DINOv2 backbone must expose prepare_tokens_with_masks "
                "for intermediate feature extraction"
            )
        try:
            return prepare(images, None)
        except TypeError:
            return prepare(images)

    def forward(self, images: Tensor) -> FeatureBatch:
        tokens = self._prepare_tokens(images)
        block_outputs = {}
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is None:
            raise AttributeError("The DINOv2 backbone must expose transformer blocks")
        for index, block in enumerate(blocks):
            tokens = block(tokens)
            if index in self.target_layers:
                block_outputs[index] = tokens
        missing = [layer for layer in self.target_layers if layer not in block_outputs]
        if missing:
            raise ValueError(f"Requested DINOv2 layers are unavailable: {missing}")

        patch_maps = []
        for layer in self.target_layers:
            layer_tokens = block_outputs[layer]
            patch_tokens = layer_tokens[:, 1 + self.register_tokens :, :]
            patch_count = patch_tokens.shape[1]
            grid = int(patch_count**0.5)
            if grid * grid != patch_count:
                raise ValueError(
                    f"Layer {layer} has {patch_count} patch tokens; expected a square grid"
                )
            patch_maps.append(patch_tokens.transpose(1, 2).reshape(-1, patch_tokens.shape[-1], grid, grid))

        norm = getattr(self.backbone, "norm", None)
        cls_tokens = norm(tokens) if norm is not None else tokens
        return FeatureBatch(tuple(patch_maps), cls_tokens[:, 0], self.target_layers)
