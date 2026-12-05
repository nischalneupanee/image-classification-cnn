"""Unit tests for image preprocessing, normalization, and augmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.config import CIFAR10_MEAN, CIFAR10_STD
from src.preprocessing import (
    denormalize_image,
    ensure_rgb_image,
    get_eval_transforms,
    get_train_transforms,
    preprocess_image,
)


def test_ensure_rgb_converts_grayscale_and_rgba() -> None:
    gray = Image.new("L", (40, 40), color=128)
    rgba = Image.new("RGBA", (40, 40), color=(10, 20, 30, 255))

    assert ensure_rgb_image(gray).mode == "RGB"
    assert ensure_rgb_image(rgba).mode == "RGB"


def test_preprocess_image_output_shape_and_normalization() -> None:
    solid = Image.new("RGB", (64, 48), color=(0, 0, 0))
    tensor = preprocess_image(solid, image_size=32)

    assert tensor.shape == (1, 3, 32, 32)
    assert tensor.dtype == torch.float32

    for ch in range(3):
        expected = (0.0 - CIFAR10_MEAN[ch]) / CIFAR10_STD[ch]
        assert torch.allclose(tensor[0, ch], torch.full((32, 32), expected), atol=1e-4)


def test_eval_transforms_are_deterministic() -> None:
    rng = np.random.default_rng(7)
    img = Image.fromarray(rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8))
    eval_tf = get_eval_transforms(image_size=32)

    t1 = eval_tf(img)
    t2 = eval_tf(img)
    assert torch.equal(t1, t2)


def test_train_transforms_produce_expected_shape() -> None:
    rng = np.random.default_rng(9)
    img = Image.fromarray(rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8))
    train_tf = get_train_transforms(image_size=32)
    tensor = train_tf(img)
    assert tensor.shape == (3, 32, 32)


def test_denormalize_image_restores_unit_range() -> None:
    img = Image.new("RGB", (32, 32), color=(120, 180, 60))
    tensor = preprocess_image(img, image_size=32)
    restored = denormalize_image(tensor)

    assert restored.shape == (32, 32, 3)
    assert restored.min() >= 0.0
    assert restored.max() <= 1.0


def test_preprocess_rejects_empty_and_corrupt_files(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        preprocess_image(empty_file)

    corrupt_file = tmp_path / "corrupt.jpg"
    corrupt_file.write_bytes(b"not-a-valid-image")
    with pytest.raises(ValueError, match="Unable to read"):
        preprocess_image(corrupt_file)
