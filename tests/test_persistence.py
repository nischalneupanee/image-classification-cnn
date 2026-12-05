"""Unit tests for model checkpoint saving, loading, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config import CIFAR10_CLASSES, ProjectConfig
from src.model import Cifar10CNN
from src.model_persistence import load_checkpoint, save_checkpoint


def test_save_and_reload_checkpoint_preserves_weights_and_metadata(tmp_path: Path) -> None:
    cfg = ProjectConfig(data_dir=tmp_path / "data", models_dir=tmp_path / "models", device="cpu")
    model = Cifar10CNN(in_channels=3, num_classes=10, dropout=0.3)

    ckpt_path = save_checkpoint(
        checkpoint_path=cfg.checkpoint_path,
        model=model,
        config=cfg,
        epoch=5,
        best_val_metrics={"val_loss": 0.85, "val_acc": 0.72},
        history={"epoch": [1, 2, 3, 4, 5]},
    )

    reloaded, payload = load_checkpoint(ckpt_path, device="cpu")

    assert not reloaded.training
    assert payload["epoch"] == 5
    assert payload["class_names"] == list(CIFAR10_CLASSES)
    assert payload["best_val_metrics"]["val_loss"] == 0.85

    for p_orig, p_new in zip(model.parameters(), reloaded.parameters()):
        assert torch.equal(p_orig.cpu(), p_new.cpu())


def test_load_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt", device="cpu")


def test_load_corrupt_or_incomplete_checkpoint_raises_error(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.pt"
    corrupt_path.write_bytes(b"corrupted bytes")
    with pytest.raises(RuntimeError, match="Failed to load checkpoint"):
        load_checkpoint(corrupt_path, device="cpu")

    incomplete_path = tmp_path / "incomplete.pt"
    torch.save({"model_state_dict": {}}, incomplete_path)
    with pytest.raises(ValueError, match="missing required keys"):
        load_checkpoint(incomplete_path, device="cpu")
