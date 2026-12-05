"""Central configuration and reproducibility utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

CIFAR10_CLASSES: tuple[str, ...] = (
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
)

CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)


def resolve_device(preferred: str | None = None) -> torch.device:
    """Return the selected PyTorch device, falling back to CPU when CUDA is unavailable."""
    if preferred:
        requested = preferred.strip().lower()
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Initialize Python, NumPy, and PyTorch random number generators."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass
class ProjectConfig:
    """Configuration for CIFAR-10 dataset, CNN architecture, training, and persistence."""

    dataset_name: str = "CIFAR-10"
    num_classes: int = 10
    image_size: int = 32
    in_channels: int = 3
    batch_size: int = 128
    epochs: int = 15
    learning_rate: float = 0.001
    optimizer_name: str = "Adam"
    seed: int = 42
    val_fraction: float = 0.10
    dropout: float = 0.3
    num_workers: int = 2
    data_dir: Path = field(default_factory=lambda: Path("data"))
    models_dir: Path = field(default_factory=lambda: Path("models"))
    checkpoint_filename: str = "best_cnn_cifar10.pt"
    history_filename: str = "training_history.json"
    evaluation_filename: str = "evaluation_results.json"
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.models_dir = Path(self.models_dir)
        self.validate()

    def validate(self) -> None:
        """Validate configuration values and raise ValueError on invalid settings."""
        if self.num_classes != 10:
            raise ValueError(f"num_classes must be 10 for CIFAR-10, got {self.num_classes}.")
        if self.image_size <= 0:
            raise ValueError(f"image_size must be positive, got {self.image_size}.")
        if self.in_channels != 3:
            raise ValueError(f"in_channels must be 3 for RGB images, got {self.in_channels}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}.")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError(f"val_fraction must be between 0 and 1, got {self.val_fraction}.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")

    @property
    def checkpoint_path(self) -> Path:
        return self.models_dir / self.checkpoint_filename

    @property
    def history_path(self) -> Path:
        return self.models_dir / self.history_filename

    @property
    def evaluation_path(self) -> Path:
        return self.models_dir / self.evaluation_filename

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        raw = asdict(self)
        raw["data_dir"] = str(self.data_dir)
        raw["models_dir"] = str(self.models_dir)
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectConfig:
        """Reconstruct a ProjectConfig from a serialized dictionary."""
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)
