"""Name-based registry for model strategies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable

from torch import nn

from ..config import DecoderConfig


Builder = Callable[[DecoderConfig, int], nn.Module]


@dataclass(frozen=True)
class StrategySpec:
    name: str
    description: str
    trained: bool = True
    inference_only: bool = False


class StrategyRegistry:
    def __init__(self) -> None:
        self._builders: Dict[str, Builder] = {}
        self._specs: Dict[str, StrategySpec] = {}

    def register(
        self,
        name: str,
        builder: Builder,
        description: str,
        *,
        trained: bool = True,
        inference_only: bool = False,
    ) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("strategy name must not be empty")
        if key in self._builders:
            raise KeyError(f"strategy already registered: {key}")
        self._builders[key] = builder
        self._specs[key] = StrategySpec(key, description, trained, inference_only)

    def build(self, name: str, config: DecoderConfig, in_channels: int = 1024) -> nn.Module:
        key = name.strip().lower()
        try:
            builder = self._builders[key]
        except KeyError as exc:
            available = ", ".join(sorted(self._builders))
            raise KeyError(f"unknown strategy {name!r}; available: {available}") from exc
        return builder(config, in_channels)

    def specs(self) -> Iterable[StrategySpec]:
        return tuple(self._specs[key] for key in sorted(self._specs))

    def get(self, name: str) -> StrategySpec:
        return self._specs[name.strip().lower()]


REGISTRY = StrategyRegistry()
