"""Small, framework-independent LoRA utilities for adapted encoders."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    """A frozen linear layer plus a low-rank trainable update."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout)
        # Keep the names compatible with the experiment checkpoints.
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, inputs: Tensor) -> Tensor:
        base_output = self.base(inputs)
        update = torch.matmul(self.dropout(inputs), self.lora_A.t())
        update = torch.matmul(update, self.lora_B.t())
        return base_output + self.scaling * update


def inject_lora(
    module: nn.Module,
    name_patterns: Sequence[str] = ("qkv", "proj", "fc1", "fc2"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> int:
    """Replace matching ``nn.Linear`` children and return the replacement count."""

    replaced = 0
    for child_name, child in list(module.named_children()):
        full_name = child_name.lower()
        if isinstance(child, nn.Linear) and any(pattern.lower() in full_name for pattern in name_patterns):
            setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1
        else:
            replaced += inject_lora(child, name_patterns, rank, alpha, dropout)
    return replaced


def inject_dinov2_lora(
    encoder: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    blocks: Optional[Sequence[int]] = None,
    targets: Sequence[str] = ("qkv", "proj"),
) -> int:
    """Inject checkpoint-compatible LoRA into selected DINOv2 attention blocks."""

    backbone = getattr(encoder, "backbone", encoder)
    transformer_blocks = getattr(backbone, "blocks", None)
    if transformer_blocks is None:
        raise AttributeError("encoder must expose a DINOv2 backbone with blocks")
    selected = tuple(range(len(transformer_blocks))) if blocks is None else tuple(int(i) for i in blocks)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    replaced = 0
    for index in selected:
        block = transformer_blocks[index]
        attention = getattr(block, "attn")
        for name in targets:
            old = getattr(attention, name)
            if isinstance(old, LoRALinear):
                continue
            wrapped = LoRALinear(old, rank=rank, alpha=alpha, dropout=dropout)
            wrapped = wrapped.to(device=old.weight.device, dtype=old.weight.dtype)
            setattr(attention, name, wrapped)
            wrapped.lora_A.requires_grad_(True)
            wrapped.lora_B.requires_grad_(True)
            replaced += 1
    return replaced


def trainable_parameters(module: nn.Module) -> Iterable[nn.Parameter]:
    """Yield only parameters intended for adaptation/training."""

    return (parameter for parameter in module.parameters() if parameter.requires_grad)
