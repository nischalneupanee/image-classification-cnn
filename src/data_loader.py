"""CIFAR-10 dataset loading, reproducible splitting, and DataLoader creation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from src.config import CIFAR10_CLASSES, ProjectConfig
from src.preprocessing import get_eval_transforms, get_train_transforms


class TransformSubset(Dataset):
    """Dataset view over a subset of indices with an independent transform."""

    def __init__(
        self,
        dataset: Dataset,
        indices: Sequence[int],
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        image, target = self.dataset[self.indices[idx]]
        if self.transform is not None:
            image = self.transform(image)
        return image, int(target)


@dataclass(frozen=True)
class DatasetSplitInfo:
    """Metadata describing the dataset split sizes and indices."""

    total_train_pool: int
    train_size: int
    val_size: int
    test_size: int
    train_indices: list[int]
    val_indices: list[int]


def split_train_val_indices(
    num_samples: int,
    val_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Create reproducible, disjoint train and validation index lists."""
    if num_samples < 2:
        raise ValueError(f"Need at least 2 samples to split, got {num_samples}.")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be between 0 and 1, got {val_fraction}.")

    val_size = max(1, int(round(num_samples * val_fraction)))
    train_size = num_samples - val_size
    if train_size < 1:
        raise ValueError("Validation fraction leaves zero training samples.")

    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(num_samples, generator=generator).tolist()
    val_indices = permutation[:val_size]
    train_indices = permutation[val_size:]
    return train_indices, val_indices


def load_cifar10_datasets(
    data_dir: str | Path = "data",
    download: bool = True,
) -> tuple[datasets.CIFAR10, datasets.CIFAR10]:
    """Load raw CIFAR-10 training (50,000) and official test (10,000) datasets."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    try:
        train_pool = datasets.CIFAR10(root=str(root), train=True, download=download, transform=None)
        test_dataset = datasets.CIFAR10(root=str(root), train=False, download=download, transform=None)
    except RuntimeError as exc:
        mode = "download or load" if download else "load offline"
        raise RuntimeError(
            f"Failed to {mode} CIFAR-10 dataset in '{root}'. "
            "Check network connectivity or verify that the CIFAR-10 archive is present."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Unexpected error loading CIFAR-10 from '{root}': {exc}") from exc

    return train_pool, test_dataset


def create_data_loaders(
    config: ProjectConfig,
    download: bool = True,
    train_pool: Dataset | None = None,
    test_pool: Dataset | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, DatasetSplitInfo]:
    """Build reproducible train, validation, and test DataLoaders."""
    if train_pool is None or test_pool is None:
        loaded_train, loaded_test = load_cifar10_datasets(config.data_dir, download=download)
        train_pool = train_pool if train_pool is not None else loaded_train
        test_pool = test_pool if test_pool is not None else loaded_test

    train_indices, val_indices = split_train_val_indices(
        num_samples=len(train_pool),
        val_fraction=config.val_fraction,
        seed=config.seed,
    )

    train_transform = get_train_transforms(image_size=config.image_size)
    eval_transform = get_eval_transforms(image_size=config.image_size)

    train_subset = TransformSubset(train_pool, train_indices, transform=train_transform)
    val_subset = TransformSubset(train_pool, val_indices, transform=eval_transform)
    test_subset = TransformSubset(test_pool, list(range(len(test_pool))), transform=eval_transform)

    pin_memory = config.device.startswith("cuda") and torch.cuda.is_available()
    generator = torch.Generator().manual_seed(config.seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )

    split_info = DatasetSplitInfo(
        total_train_pool=len(train_pool),
        train_size=len(train_subset),
        val_size=len(val_subset),
        test_size=len(test_subset),
        train_indices=train_indices,
        val_indices=val_indices,
    )
    return train_loader, val_loader, test_loader, split_info


def get_class_distribution(
    dataset: Any,
    indices: Sequence[int] | None = None,
    class_names: Sequence[str] = CIFAR10_CLASSES,
) -> dict[str, int]:
    """Compute per-class sample counts for a dataset or subset of indices."""
    targets: Sequence[int]
    if hasattr(dataset, "targets"):
        raw_targets = dataset.targets
        if indices is not None:
            targets = [int(raw_targets[i]) for i in indices]
        else:
            targets = [int(t) for t in raw_targets]
    else:
        idx_list = indices if indices is not None else range(len(dataset))
        targets = [int(dataset[i][1]) for i in idx_list]

    counts = Counter(targets)
    return {class_names[i]: int(counts.get(i, 0)) for i in range(len(class_names))}


def get_sample_images(
    dataset: Any,
    num_samples: int = 10,
    seed: int = 42,
    class_names: Sequence[str] = CIFAR10_CLASSES,
) -> list[tuple[np.ndarray, str, int]]:
    """Return representative (H, W, 3) uint8 images, class names, and label indices."""
    rng = np.random.default_rng(seed)
    total = len(dataset)
    count = min(num_samples, total)
    chosen = rng.choice(total, size=count, replace=False)
    samples: list[tuple[np.ndarray, str, int]] = []
    for idx in chosen:
        img, label = dataset[int(idx)]
        arr = np.asarray(img, dtype=np.uint8)
        samples.append((arr, class_names[int(label)], int(label)))
    return samples
