"""Manifest-backed image/mask dataset with conservative dependencies."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .manifest import ManifestRecord
from .transforms import MaskSafeAugment


class ImageMaskDataset(Dataset):
    """Read images and optional masks from manifest records.

    Returned dictionaries are intentionally simple and collate cleanly with
    the default PyTorch collator.  A custom transform may return an image
    tensor, or a ``(image, mask)`` pair when mask-aware augmentation is needed.
    """

    def __init__(
        self,
        records: Sequence[ManifestRecord],
        image_root: Optional[str] = None,
        mask_root: Optional[str] = None,
        image_size: int = 1036,
        transform: Optional[Callable] = None,
        augment: bool = False,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.records = list(records)
        self.image_root = Path(image_root) if image_root else None
        self.mask_root = Path(mask_root) if mask_root else None
        self.image_size = int(image_size)
        self.transform = transform
        self.augment = bool(augment)
        self.augmenter = MaskSafeAugment() if self.augment else None
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.records)

    def _resolve(self, value: str, root: Optional[Path]) -> Path:
        path = Path(value)
        if not path.is_absolute() and root is not None:
            path = root / path
        return path

    def _load_image(self, image: Image.Image) -> Tensor:
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        return (tensor - self.mean) / self.std

    def _load_mask(self, mask: Optional[Image.Image]) -> Optional[Tensor]:
        if mask is None:
            return None
        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        array = np.asarray(mask, dtype=np.float32) / 255.0
        return torch.from_numpy((array > 0.5).astype(np.float32)).unsqueeze(0)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        image_path = self._resolve(record.image, self.image_root)
        mask_path = self._resolve(record.mask, self.mask_root) if record.mask else None
        image_pil = Image.open(image_path).convert("RGB")
        mask_pil = Image.open(mask_path).convert("L") if mask_path is not None and mask_path.exists() else None
        if self.augmenter is not None:
            image_pil, mask_pil = self.augmenter(image_pil, mask_pil)
        image = self._load_image(image_pil)
        mask = self._load_mask(mask_pil)
        if self.transform is not None:
            transformed = self.transform(image, mask)
            if isinstance(transformed, tuple):
                image, mask = transformed
            else:
                image = transformed
        result: Dict[str, object] = {
            "image": image,
            "mask": mask if mask is not None else torch.zeros(1, self.image_size, self.image_size),
            "has_mask": mask is not None,
            "label": -1 if record.label is None else record.label,
            "id": record.sample_id or record.image,
            "domain": record.domain or "unknown",
        }
        return result


class EpochManifestDataset(ImageMaskDataset):
    """Manifest dataset backed by per-epoch index files."""

    def __init__(self, records: Sequence[ManifestRecord], epoch_index_dir: str, **kwargs) -> None:
        super().__init__(records, **kwargs)
        self.epoch_index_dir = Path(epoch_index_dir)
        self._active_indices = list(range(len(self.records)))

    def set_epoch(self, epoch: int) -> None:
        npz_path = self.epoch_index_dir / f"epoch_{epoch + 1:03d}.npz"
        npy_path = self.epoch_index_dir / f"epoch_{epoch + 1:03d}.npy"
        path = npz_path if npz_path.exists() else npy_path
        if not path.exists():
            raise FileNotFoundError(f"missing epoch index file: {npz_path}")
        payload = np.load(path)
        if isinstance(payload, np.lib.npyio.NpzFile):
            if "indices" not in payload:
                raise ValueError(f"{path} must contain an 'indices' array")
            indices = payload["indices"]
            payload.close()
        else:
            indices = payload
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if np.any(indices < 0) or np.any(indices >= len(self.records)):
            raise IndexError(f"epoch index file contains out-of-range record indices: {path}")
        self._active_indices = indices.tolist()

    def __len__(self) -> int:
        return len(self._active_indices)

    def __getitem__(self, index: int) -> Dict[str, object]:
        return super().__getitem__(self._active_indices[index])
