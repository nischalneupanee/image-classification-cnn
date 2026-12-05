"""Checkpoint saving, loading, and validation for trained CNN models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.config import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD, ProjectConfig, resolve_device
from src.model import Cifar10CNN

REQUIRED_CHECKPOINT_KEYS = {
    "model_state_dict",
    "model_config",
    "training_config",
    "class_names",
    "normalization",
    "best_val_metrics",
    "epoch",
}


def save_checkpoint(
    checkpoint_path: str | Path,
    model: Cifar10CNN,
    config: ProjectConfig,
    epoch: int,
    best_val_metrics: dict[str, Any],
    history: dict[str, list[float]] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model state_dict and full metadata to a checkpoint file."""
    target = Path(checkpoint_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "in_channels": model.in_channels,
            "num_classes": model.num_classes,
            "dropout": model.dropout_rate,
            "image_size": config.image_size,
        },
        "training_config": config.to_dict(),
        "class_names": list(CIFAR10_CLASSES),
        "normalization": {
            "mean": list(CIFAR10_MEAN),
            "std": list(CIFAR10_STD),
        },
        "best_val_metrics": dict(best_val_metrics),
        "history": history or {},
        "epoch": int(epoch),
    }
    if extra_metadata:
        payload["metadata"] = dict(extra_metadata)

    torch.save(payload, target)
    return target


def _torch_load_checkpoint(path: Path, map_location: torch.device) -> Any:
    """Load a checkpoint safely, using weights_only=True when supported."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        # Older PyTorch versions do not accept weights_only.
        return torch.load(path, map_location=map_location)


def validate_checkpoint_payload(payload: Any) -> dict[str, Any]:
    """Verify that a loaded checkpoint object has the expected structure."""
    if not isinstance(payload, dict):
        raise ValueError("Invalid checkpoint format: expected a dictionary payload.")

    missing = REQUIRED_CHECKPOINT_KEYS - set(payload.keys())
    if missing:
        raise ValueError(f"Checkpoint is missing required keys: {sorted(missing)}")

    if not isinstance(payload["model_state_dict"], dict):
        raise ValueError("Checkpoint 'model_state_dict' must be a dictionary.")

    model_cfg = payload["model_config"]
    if not isinstance(model_cfg, dict):
        raise ValueError("Checkpoint 'model_config' must be a dictionary.")

    return payload


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[Cifar10CNN, dict[str, Any]]:
    """Load a Cifar10CNN model and its metadata from a checkpoint file.

    Returns the model in evaluation mode on the target device along with the
    validated checkpoint metadata dictionary.
    """
    path = Path(checkpoint_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found at '{path}'.")

    target_device = device if isinstance(device, torch.device) else resolve_device(device)

    try:
        raw_payload = _torch_load_checkpoint(path, map_location=target_device)
    except Exception as exc:
        raise RuntimeError(f"Failed to load checkpoint from '{path}': {exc}") from exc

    payload = validate_checkpoint_payload(raw_payload)
    model_cfg = payload["model_config"]

    model = Cifar10CNN(
        in_channels=int(model_cfg.get("in_channels", 3)),
        num_classes=int(model_cfg.get("num_classes", 10)),
        dropout=float(model_cfg.get("dropout", 0.3)),
    )

    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise RuntimeError(f"Checkpoint weights do not match Cifar10CNN architecture: {exc}") from exc

    model.to(target_device)
    model.eval()

    image_size = int(model_cfg.get("image_size", 32))
    expected_classes = int(model_cfg.get("num_classes", 10))
    with torch.inference_mode():
        dummy = torch.zeros((1, model.in_channels, image_size, image_size), device=target_device)
        output = model(dummy)
        if output.shape != (1, expected_classes):
            raise ValueError(
                f"Loaded model produced unexpected output shape {tuple(output.shape)}, "
                f"expected (1, {expected_classes})."
            )

    return model, payload
