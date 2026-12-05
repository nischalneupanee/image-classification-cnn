"""Image preprocessing, augmentation, and inference preparation pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torchvision import transforms

from src.config import CIFAR10_MEAN, CIFAR10_STD


def ensure_rgb_image(image: Image.Image | str | Path) -> Image.Image:
    """Validate and convert an input image or path into a 3-channel RGB Pillow image."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Image file is empty: {path}")
        try:
            with Image.open(path) as img:
                img.load()
                return img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Unable to read image file '{path}': {exc}") from exc

    if isinstance(image, Image.Image):
        try:
            image.load()
            return image.convert("RGB")
        except Exception as exc:
            raise ValueError(f"Unable to process Pillow image: {exc}") from exc

    raise TypeError(
        f"Unsupported image input type {type(image).__name__}; expected PIL.Image.Image, str, or Path."
    )


def get_train_transforms(
    image_size: int = 32,
    mean: Sequence[float] = CIFAR10_MEAN,
    std: Sequence[float] = CIFAR10_STD,
) -> transforms.Compose:
    """Return the training transformation pipeline with data augmentation."""
    return transforms.Compose(
        [
            transforms.RandomCrop(image_size, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=tuple(mean), std=tuple(std)),
        ]
    )


def get_eval_transforms(
    image_size: int = 32,
    mean: Sequence[float] = CIFAR10_MEAN,
    std: Sequence[float] = CIFAR10_STD,
) -> transforms.Compose:
    """Return the deterministic validation and test transformation pipeline."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=tuple(mean), std=tuple(std)),
        ]
    )


def get_inference_transforms(
    image_size: int = 32,
    mean: Sequence[float] = CIFAR10_MEAN,
    std: Sequence[float] = CIFAR10_STD,
) -> transforms.Compose:
    """Return the deterministic transformation pipeline for single-image inference."""
    return get_eval_transforms(image_size=image_size, mean=mean, std=std)


def preprocess_image(
    image: Image.Image | str | Path,
    image_size: int = 32,
    mean: Sequence[float] = CIFAR10_MEAN,
    std: Sequence[float] = CIFAR10_STD,
) -> torch.Tensor:
    """Convert an image into a normalized (1, 3, H, W) tensor ready for model inference."""
    rgb_image = ensure_rgb_image(image)
    pipeline = get_inference_transforms(image_size=image_size, mean=mean, std=std)
    tensor = pipeline(rgb_image)
    return tensor.unsqueeze(0)


def denormalize_image(
    tensor: torch.Tensor,
    mean: Sequence[float] = CIFAR10_MEAN,
    std: Sequence[float] = CIFAR10_STD,
) -> np.ndarray:
    """Convert a normalized (3, H, W) tensor into a displayable (H, W, 3) float32 array in [0, 1]."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise ValueError(f"Expected a (3, H, W) tensor, got shape {tuple(tensor.shape)}.")

    img = tensor.detach().cpu().clone()
    mean_t = torch.tensor(mean, dtype=img.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=img.dtype).view(3, 1, 1)
    img = img * std_t + mean_t
    img = torch.clamp(img, 0.0, 1.0)
    return img.permute(1, 2, 0).numpy()
