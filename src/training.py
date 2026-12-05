"""PyTorch training and validation pipeline for CIFAR-10 CNN."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import ProjectConfig, resolve_device, set_seed
from src.data_loader import create_data_loaders
from src.model import Cifar10CNN
from src.model_persistence import save_checkpoint


@dataclass
class TrainingResult:
    """Summary of a completed training run."""

    model: Cifar10CNN
    history: dict[str, list[float]]
    best_epoch: int
    best_val_loss: float
    best_val_acc: float
    checkpoint_path: Path
    history_path: Path
    device_used: str
    total_time_sec: float


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train the model for one epoch and return ``(epoch_loss, epoch_accuracy)``."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

    if total == 0:
        raise ValueError("Training DataLoader yielded 0 samples.")

    return running_loss / total, correct / total


def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate the model for one epoch and return ``(val_loss, val_accuracy)``."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            running_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += batch_size

    if total == 0:
        raise ValueError("Validation DataLoader yielded 0 samples.")

    return running_loss / total, correct / total


def save_training_history(history: dict[str, Any], path: str | Path) -> Path:
    """Persist training history dictionary as JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return target


def load_training_history(path: str | Path) -> dict[str, Any] | None:
    """Load training history JSON if it exists, otherwise return None."""
    target = Path(path)
    if not target.exists() or not target.is_file():
        return None
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def _is_better_checkpoint(
    val_loss: float,
    val_acc: float,
    best_val_loss: float,
    best_val_acc: float,
) -> bool:
    """Select lower validation loss, breaking exact ties by higher validation accuracy."""
    if val_loss < best_val_loss:
        return True
    if val_loss == best_val_loss and val_acc > best_val_acc:
        return True
    return False


def train_model(
    config: ProjectConfig,
    train_loader: DataLoader | None = None,
    val_loader: DataLoader | None = None,
    download: bool = True,
    progress_callback: Callable[[int, int, dict[str, float]], None] | None = None,
) -> TrainingResult:
    """Run the full training and validation loop and save the best checkpoint."""
    config.validate()
    set_seed(config.seed)
    device = resolve_device(config.device)

    if train_loader is None or val_loader is None:
        auto_train, auto_val, _, _ = create_data_loaders(config, download=download)
        train_loader = train_loader or auto_train
        val_loader = val_loader or auto_val

    model = Cifar10CNN(
        in_channels=config.in_channels,
        num_classes=config.num_classes,
        dropout=config.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_time_sec": [],
    }

    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_epoch = 0
    start_time = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        epoch_elapsed = time.perf_counter() - epoch_start
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["epoch"].append(float(epoch))
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["lr"].append(current_lr)
        history["epoch_time_sec"].append(float(epoch_elapsed))

        if _is_better_checkpoint(val_loss, val_acc, best_val_loss, best_val_acc):
            best_val_loss = float(val_loss)
            best_val_acc = float(val_acc)
            best_epoch = epoch
            save_checkpoint(
                checkpoint_path=config.checkpoint_path,
                model=model,
                config=config,
                epoch=best_epoch,
                best_val_metrics={
                    "val_loss": best_val_loss,
                    "val_acc": best_val_acc,
                    "train_loss": float(train_loss),
                    "train_acc": float(train_acc),
                },
                history=history,
                extra_metadata={"device_used": str(device)},
            )

        if progress_callback is not None:
            progress_callback(
                epoch,
                config.epochs,
                {
                    "train_loss": float(train_loss),
                    "train_acc": float(train_acc),
                    "val_loss": float(val_loss),
                    "val_acc": float(val_acc),
                    "lr": current_lr,
                    "best_epoch": float(best_epoch),
                    "best_val_loss": best_val_loss,
                    "best_val_acc": best_val_acc,
                },
            )

    total_time = time.perf_counter() - start_time
    history_payload: dict[str, Any] = {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "device_used": str(device),
        "total_time_sec": float(total_time),
        "config": config.to_dict(),
    }
    save_training_history(history_payload, config.history_path)

    return TrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_acc=best_val_acc,
        checkpoint_path=config.checkpoint_path,
        history_path=config.history_path,
        device_used=str(device),
        total_time_sec=float(total_time),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Cifar10CNN on CIFAR-10.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=0.001, help="Initial learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset directory.")
    parser.add_argument("--models-dir", type=str, default="models", help="Model output directory.")
    parser.add_argument("--device", type=str, default=None, help="Device override (cpu or cuda).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = ProjectConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        data_dir=Path(args.data_dir),
        models_dir=Path(args.models_dir),
        device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
    )

    def _log_progress(ep: int, total_ep: int, metrics: dict[str, float]) -> None:
        print(
            f"Epoch {ep:02d}/{total_ep:02d} | "
            f"train_loss={metrics['train_loss']:.4f} train_acc={metrics['train_acc']:.4f} | "
            f"val_loss={metrics['val_loss']:.4f} val_acc={metrics['val_acc']:.4f} | "
            f"lr={metrics['lr']:.6f}"
        )

    result = train_model(cfg, progress_callback=_log_progress)
    print(
        f"Training complete in {result.total_time_sec:.2f}s on {result.device_used}. "
        f"Best epoch={result.best_epoch} (val_loss={result.best_val_loss:.4f}, "
        f"val_acc={result.best_val_acc:.4f}). Saved checkpoint to {result.checkpoint_path}."
    )
