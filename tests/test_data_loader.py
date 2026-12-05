"""Unit tests for dataset loading, splitting, and DataLoader construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from torch.utils.data import Dataset

from src.config import CIFAR10_CLASSES, ProjectConfig
from src.data_loader import (
    create_data_loaders,
    get_class_distribution,
    load_cifar10_datasets,
    split_train_val_indices,
)


class _DummyImageDataset(Dataset):
    def __init__(self, num_samples: int = 100, num_classes: int = 10) -> None:
        self.targets = [i % num_classes for i in range(num_samples)]
        rng = np.random.default_rng(123)
        self._images = [
            Image.fromarray(rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8))
            for _ in range(num_samples)
        ]

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self._images[idx], self.targets[idx]


def test_split_train_val_indices_is_disjoint_and_reproducible() -> None:
    train_a, val_a = split_train_val_indices(num_samples=100, val_fraction=0.10, seed=42)
    train_b, val_b = split_train_val_indices(num_samples=100, val_fraction=0.10, seed=42)

    assert train_a == train_b
    assert val_a == val_b
    assert len(train_a) == 90
    assert len(val_a) == 10
    assert set(train_a).isdisjoint(set(val_a))
    assert set(train_a) | set(val_a) == set(range(100))


def test_create_data_loaders_with_controlled_datasets(tmp_path: Path) -> None:
    train_pool = _DummyImageDataset(num_samples=100)
    test_pool = _DummyImageDataset(num_samples=30)
    cfg = ProjectConfig(
        batch_size=16,
        val_fraction=0.10,
        seed=42,
        num_workers=0,
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        device="cpu",
    )

    train_loader, val_loader, test_loader, split_info = create_data_loaders(
        cfg, download=False, train_pool=train_pool, test_pool=test_pool
    )

    assert split_info.train_size == 90
    assert split_info.val_size == 10
    assert split_info.test_size == 30
    assert len(train_loader.dataset) == 90
    assert len(val_loader.dataset) == 10
    assert len(test_loader.dataset) == 30

    batch_x, batch_y = next(iter(train_loader))
    assert batch_x.shape == (16, 3, 32, 32)
    assert batch_y.shape == (16,)


def test_get_class_distribution_counts_all_classes() -> None:
    ds = _DummyImageDataset(num_samples=50, num_classes=10)
    dist = get_class_distribution(ds)
    assert len(dist) == 10
    assert list(dist.keys()) == list(CIFAR10_CLASSES)
    assert sum(dist.values()) == 50
    assert all(count == 5 for count in dist.values())


def test_load_cifar10_offline_missing_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Failed to load offline CIFAR-10"):
        load_cifar10_datasets(data_dir=tmp_path / "missing_data", download=False)
