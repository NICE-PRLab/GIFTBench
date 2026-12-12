"""Built-in ForenScope strategies."""

from __future__ import annotations

from dataclasses import replace

from torch import nn

from ..config import DecoderConfig
from ..models.decoder import (
    H37OnlyDecoder,
    NoCLSDecoder,
    SingleDepthMultiScaleDecoder,
    build_decoder_from_config,
)
from .registry import REGISTRY


def _full(config: DecoderConfig, in_channels: int) -> nn.Module:
    return build_decoder_from_config(replace(config, mixer="static"), in_channels)


def _no_cls(config: DecoderConfig, in_channels: int) -> nn.Module:
    return NoCLSDecoder(
        feature_layers=config.feature_layers,
        in_channels=in_channels,
        channels=config.channels,
        image_size=config.image_size,
        mixer=config.mixer,
        film19_strength=config.film19_strength,
        film37_strength=config.film37_strength,
    )


def _h37_only(config: DecoderConfig, in_channels: int) -> nn.Module:
    return H37OnlyDecoder(
        feature_layers=config.feature_layers,
        in_channels=in_channels,
        channels=config.channels,
        image_size=config.image_size,
        mixer=config.mixer,
        use_cls=config.use_cls,
        film19_strength=config.film19_strength,
        film37_strength=config.film37_strength,
    )


def _f17_multiscale(config: DecoderConfig, in_channels: int) -> nn.Module:
    return SingleDepthMultiScaleDecoder(
        feature_layer=17,
        in_channels=in_channels,
        channels=config.channels,
        image_size=config.image_size,
        mixer=config.mixer,
        use_cls=config.use_cls,
        film19_strength=config.film19_strength,
        film37_strength=config.film37_strength,
    )


def _equal_mixer(config: DecoderConfig, in_channels: int) -> nn.Module:
    equal_config = replace(config, mixer="equal")
    return build_decoder_from_config(equal_config, in_channels)


def _dynamic_mixer(config: DecoderConfig, in_channels: int) -> nn.Module:
    dynamic_config = replace(config, mixer="dynamic")
    return build_decoder_from_config(dynamic_config, in_channels)


def register_builtins() -> None:
    if tuple(REGISTRY.specs()):
        return
    REGISTRY.register("full", _full, "final ForenScope: static LayerMixer plus CLS-FiLM")
    REGISTRY.register("no_cls", _no_cls, "full decoder without constructing CLS-FiLM")
    REGISTRY.register("h37_only", _h37_only, "H37-only multi-layer localization branch")
    REGISTRY.register("f17_multiscale", _f17_multiscale, "F17-only features at H19/H37/H74")
    REGISTRY.register(
        "equal_mixer",
        _equal_mixer,
        "inference-only equal layer weights",
        trained=False,
        inference_only=True,
    )
    REGISTRY.register(
        "dynamic_mixer",
        _dynamic_mixer,
        "input-dependent dynamic mixer (earlier variant)",
    )


register_builtins()
