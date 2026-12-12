"""Configuration dataclasses with validation and YAML loading.

Only portable configuration lives here.  Dataset-specific path logic and
cluster launch settings deliberately stay outside the model package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


def _tuple_int(values: Sequence[int]) -> Tuple[int, ...]:
    return tuple(int(value) for value in values)


@dataclass
class BackboneConfig:
    hub_path: str = ""
    model_name: str = "dinov2_vitl14_reg"
    checkpoint: Optional[str] = None
    hidden_dim: int = 1024
    target_layers: Tuple[int, ...] = (8, 11, 14, 17)
    register_tokens: int = 4
    image_size: int = 1036
    freeze: bool = True
    lora_rank: Optional[int] = None
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    lora_blocks: Optional[Tuple[int, ...]] = None
    lora_targets: Tuple[str, ...] = ("qkv", "proj")

    def __post_init__(self) -> None:
        self.target_layers = _tuple_int(self.target_layers)
        if self.lora_blocks is not None:
            self.lora_blocks = _tuple_int(self.lora_blocks)
        self.lora_targets = tuple(str(target) for target in self.lora_targets)
        if not self.target_layers:
            raise ValueError("target_layers must not be empty")
        if sorted(self.target_layers) != list(self.target_layers):
            raise ValueError("target_layers must be sorted")
        if self.hidden_dim <= 0 or self.image_size <= 0:
            raise ValueError("hidden_dim and image_size must be positive")
        if self.register_tokens < 0:
            raise ValueError("register_tokens cannot be negative")
        if self.lora_rank is not None and self.lora_rank <= 0:
            raise ValueError("lora_rank must be positive when provided")


@dataclass
class DecoderConfig:
    image_size: int = 1036
    feature_layers: Tuple[int, ...] = (8, 11, 14, 17)
    scales: Tuple[int, ...] = (74, 37, 19)
    channels: int = 128
    mixer: str = "static"
    use_cls: bool = True
    film19_strength: float = 1.0
    film37_strength: float = 0.25
    aux_weights: Dict[int, float] = field(
        default_factory=lambda: {19: 0.1, 37: 0.2, 74: 0.3}
    )
    active_scales: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        self.feature_layers = _tuple_int(self.feature_layers)
        self.scales = _tuple_int(self.scales)
        if self.active_scales is not None:
            self.active_scales = _tuple_int(self.active_scales)
        if self.channels <= 0 or self.image_size <= 0:
            raise ValueError("channels and image_size must be positive")
        if self.mixer not in {"static", "equal", "dynamic"}:
            raise ValueError("mixer must be static, equal, or dynamic")
        if tuple(sorted(self.scales, reverse=True)) != self.scales:
            raise ValueError("scales must be in descending spatial order")
        if self.active_scales is not None and not set(self.active_scales).issubset(self.scales):
            raise ValueError("active_scales must be drawn from scales")


@dataclass
class DataConfig:
    train_manifest: Optional[str] = None
    val_manifest: Optional[str] = None
    image_root: Optional[str] = None
    mask_root: Optional[str] = None
    epoch_index_dir: Optional[str] = None
    image_size: int = 1036
    batch_size: int = 8
    num_workers: int = 4
    real_weight: float = 0.3
    augment: bool = True
    drop_last: bool = True


@dataclass
class TrainConfig:
    epochs: int = 5
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_steps: int = 500
    min_lr: float = 5e-7
    amp: bool = True
    amp_dtype: str = "bfloat16"
    grad_clip: Optional[float] = 1.0
    ema_decay: Optional[float] = 0.999
    output_dir: str = "./runs/forenscope"
    resume: Optional[str] = None
    log_every: int = 50
    cls_head_lr: float = 3e-4
    lora_lr: float = 1e-5
    patience: int = 5


@dataclass
class ExperimentConfig:
    seed: int = 42
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ExperimentConfig":
        data = dict(raw)
        data["backbone"] = BackboneConfig(**dict(data.get("backbone", {})))
        data["decoder"] = DecoderConfig(**dict(data.get("decoder", {})))
        data["data"] = DataConfig(**dict(data.get("data", {})))
        data["train"] = TrainConfig(**dict(data.get("train", {})))
        return cls(seed=int(data.get("seed", 42)), **{
            key: data[key] for key in ("backbone", "decoder", "data", "train")
        })

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise RuntimeError("PyYAML is required to load YAML configs") from exc
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if "defaults" in raw:
            default_path = config_path.parent / str(raw.pop("defaults"))
            if default_path.suffix == "":
                default_path = default_path.with_suffix(".yaml")
            base = cls._read_yaml_mapping(default_path)
            raw = cls._deep_merge(base, raw)
        return cls.from_mapping(raw)

    @staticmethod
    def _read_yaml_mapping(path: Path) -> Dict[str, Any]:
        import yaml

        with path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}

    @staticmethod
    def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
        merged = dict(base)
        for key, value in override.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                merged[key] = ExperimentConfig._deep_merge(merged[key], value)
            else:
                merged[key] = value
        return merged
