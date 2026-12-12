"""Small mask-safe augmentations with no vision-framework dependency."""

from __future__ import annotations

import io
import random
from typing import Optional, Tuple

from PIL import Image, ImageEnhance, ImageFilter, ImageOps


class MaskSafeAugment:
    """Approximate the training geometry/photometric augmentation contract.

    Geometry is applied to image and mask together; photometric operations are
    image-only; masks use nearest-neighbour resampling and are binarized after
    loading.  Keeping this transform in the public package avoids a hidden
    dependency on the lab's Albumentations setup.
    """

    def __init__(self, horizontal_p: float = 0.5, vertical_p: float = 0.2, rotate_p: float = 0.3) -> None:
        self.horizontal_p = horizontal_p
        self.vertical_p = vertical_p
        self.rotate_p = rotate_p

    def __call__(
        self, image: Image.Image, mask: Optional[Image.Image]
    ) -> Tuple[Image.Image, Optional[Image.Image]]:
        if random.random() < self.horizontal_p:
            image = ImageOps.mirror(image)
            if mask is not None:
                mask = ImageOps.mirror(mask)
        if random.random() < self.vertical_p:
            image = ImageOps.flip(image)
            if mask is not None:
                mask = ImageOps.flip(mask)
        if random.random() < self.rotate_p:
            angle = random.uniform(-15.0, 15.0)
            image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=0)
            if mask is not None:
                mask = mask.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
        if random.random() < 0.8:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.2:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.2)))
        if random.random() < 0.3:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=random.randint(60, 100))
            buffer.seek(0)
            image = Image.open(buffer).convert("RGB")
        return image, mask
