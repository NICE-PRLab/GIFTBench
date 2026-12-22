"""Explicit checkpoint serialization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch
from torch import nn

if TYPE_CHECKING:
    from ..engine.ema import ModelEMA


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    epoch: int = 0,
    ema: Optional[ModelEMA] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state: Dict[str, Any] = {"epoch": epoch, "model": _unwrap(model).state_dict()}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    if ema is not None:
        state["ema"] = ema.state_dict()
    if extra:
        state["extra"] = extra
    torch.save(state, output_path)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    ema: Optional[ModelEMA] = None,
    strict: bool = True,
    weights: str = "auto",
    allowed_mismatch_prefixes: Tuple[str, ...] = (),
) -> Dict[str, Any]:
    if weights not in {"auto", "live", "ema"}:
        raise ValueError("weights must be auto, live, or ema")
    state = torch.load(path, map_location="cpu", weights_only=False)
    payload = state
    if isinstance(state, dict):
        if weights == "ema":
            if "ema_decoder" in state:
                payload = state["ema_decoder"]
            elif isinstance(state.get("ema"), dict) and "shadow" in state["ema"]:
                payload = state["ema"]["shadow"]
            else:
                raise KeyError(f"checkpoint has no EMA weights: {list(state)}")
        else:
            payload = state.get("model", state.get("decoder", state))
    if allowed_mismatch_prefixes:
        incompatible = _unwrap(model).load_state_dict(payload, strict=False)
        invalid_missing = [
            key for key in incompatible.missing_keys
            if not key.startswith(allowed_mismatch_prefixes)
        ]
        invalid_unexpected = [
            key for key in incompatible.unexpected_keys
            if not key.startswith(allowed_mismatch_prefixes)
        ]
        if invalid_missing or invalid_unexpected:
            raise RuntimeError(
                f"checkpoint mismatch missing={invalid_missing} unexpected={invalid_unexpected}"
            )
    else:
        _unwrap(model).load_state_dict(payload, strict=strict)
    if isinstance(state, dict):
        if optimizer is not None and "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        if ema is not None and "ema" in state:
            ema.load_state_dict(state["ema"])
    return state if isinstance(state, dict) else {"model": state}


def load_cls_head(path: str | Path, model: nn.Module, strict: bool = True) -> Dict[str, Any]:
    """Load the image-level CLS head from an encoder-adaptation checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    payload = state
    if isinstance(state, dict):
        for key in ("cls_head", "state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                payload = state[key]
                break
    if not isinstance(payload, dict):
        raise TypeError("classification checkpoint must contain a state dict")
    _unwrap(model).load_state_dict(payload, strict=strict)
    return state if isinstance(state, dict) else {"model": state}
