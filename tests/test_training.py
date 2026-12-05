"""Unit tests for the PyTorch training and validation pipeline."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import ProjectConfig
from src.model import Cifar10CNN
from src.training import train_model, train_one_epoch, validate_one_epoch


def _make_synthetic_loaders(num_train: int = 32, num_val: int = 16, batch_size: int = 8):
    torch.manual_seed(0)
    train_x = torch.randn(num_train, 3, 32, 32)
    train_y = torch.randint(0, 10, (num_train,))
    val_x = torch.randn(num_val, 3, 32, 32)
    val_y = torch.randint(0, 10, (num_val,))

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def test_train_one_epoch_updates_parameters() -> None:
    train_loader, _ = _make_synthetic_loaders()
    model = Cifar10CNN()
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    before_params = [p.detach().clone() for p in model.parameters()]
    loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, torch.device("cpu"))
    after_params = list(model.parameters())

    assert loss > 0.0
    assert 0.0 <= acc <= 1.0
    assert any(not torch.equal(b, a) for b, a in zip(before_params, after_params))


def test_validate_one_epoch_does_not_update_parameters() -> None:
    _, val_loader = _make_synthetic_loaders()
    model = Cifar10CNN()
    criterion = torch.nn.CrossEntropyLoss()

    before_params = [p.detach().clone() for p in model.parameters()]
    loss, acc = validate_one_epoch(model, val_loader, criterion, torch.device("cpu"))
    after_params = list(model.parameters())

    assert loss > 0.0
    assert 0.0 <= acc <= 1.0
    assert all(torch.equal(b, a) for b, a in zip(before_params, after_params))


def test_train_model_saves_best_checkpoint_and_history(tmp_path: Path) -> None:
    train_loader, val_loader = _make_synthetic_loaders()
    cfg = ProjectConfig(
        epochs=2,
        batch_size=8,
        learning_rate=0.001,
        seed=42,
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        device="cpu",
    )

    result = train_model(cfg, train_loader=train_loader, val_loader=val_loader, download=False)

    assert result.checkpoint_path.exists()
    assert result.history_path.exists()
    assert 1 <= result.best_epoch <= 2
    assert len(result.history["train_loss"]) == 2
    assert len(result.history["val_loss"]) == 2
    assert result.best_val_loss == min(result.history["val_loss"])
