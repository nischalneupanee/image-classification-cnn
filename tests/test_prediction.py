"""Unit tests for the single-image prediction pipeline."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image
import pytest

from src.config import CIFAR10_CLASSES, ProjectConfig
from src.model import Cifar10CNN
from src.model_persistence import save_checkpoint
from src.prediction import predict_from_checkpoint, predict_image


def test_predict_image_returns_valid_probabilities() -> None:
    model = Cifar10CNN()
    img = Image.new("RGB", (64, 64), color=(50, 120, 200))

    result = predict_image(img, model=model, device="cpu", top_k=3)

    assert result.predicted_class in CIFAR10_CLASSES
    assert result.predicted_class == CIFAR10_CLASSES[result.predicted_index]
    assert len(result.probabilities) == 10
    assert all(0.0 <= p <= 1.0 for p in result.probabilities.values())
    assert math.isclose(sum(result.probabilities.values()), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(result.confidence, result.probabilities[result.predicted_class], rel_tol=1e-6)
    assert len(result.top_predictions) == 3
    assert result.top_predictions[0][0] == result.predicted_class


def test_predict_from_checkpoint_end_to_end(tmp_path: Path) -> None:
    cfg = ProjectConfig(data_dir=tmp_path / "data", models_dir=tmp_path / "models", device="cpu")
    model = Cifar10CNN()
    ckpt_path = save_checkpoint(
        checkpoint_path=cfg.checkpoint_path,
        model=model,
        config=cfg,
        epoch=1,
        best_val_metrics={"val_loss": 1.5, "val_acc": 0.4},
    )

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (40, 40), color=(200, 100, 50)).save(img_path)

    result = predict_from_checkpoint(img_path, ckpt_path, device="cpu")
    assert result.predicted_class in CIFAR10_CLASSES
    assert len(result.probabilities) == 10


def test_predict_handles_invalid_image_and_missing_checkpoint(tmp_path: Path) -> None:
    model = Cifar10CNN()
    with pytest.raises(TypeError):
        predict_image(12345, model=model, device="cpu")  # type: ignore[arg-type]

    img = Image.new("RGB", (32, 32))
    with pytest.raises(FileNotFoundError):
        predict_from_checkpoint(img, tmp_path / "nonexistent.pt", device="cpu")
