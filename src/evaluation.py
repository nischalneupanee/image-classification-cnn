"""Held-out test set evaluation and metric computation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import CIFAR10_CLASSES, ProjectConfig, resolve_device
from src.data_loader import create_data_loaders
from src.model_persistence import load_checkpoint
from src.preprocessing import denormalize_image


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device | str | None = None,
    class_names: Sequence[str] = CIFAR10_CLASSES,
    max_examples: int = 12,
) -> dict[str, Any]:
    """Evaluate a trained model on a held-out test DataLoader and return detailed metrics."""
    target_device = device if isinstance(device, torch.device) else resolve_device(device)
    model.to(target_device)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    total = 0

    all_targets: list[int] = []
    all_preds: list[int] = []
    all_confidences: list[float] = []
    correct_examples: list[dict[str, Any]] = []
    incorrect_examples: list[dict[str, Any]] = []

    with torch.inference_mode():
        for images, targets in test_loader:
            images = images.to(target_device, non_blocking=True)
            targets = targets.to(target_device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)

            batch_size = targets.size(0)
            running_loss += float(loss.item()) * batch_size
            total += batch_size

            targets_cpu = targets.cpu().tolist()
            preds_cpu = preds.cpu().tolist()
            confs_cpu = confs.cpu().tolist()

            all_targets.extend(targets_cpu)
            all_preds.extend(preds_cpu)
            all_confidences.extend(confs_cpu)

            for i in range(batch_size):
                is_correct = preds_cpu[i] == targets_cpu[i]
                if is_correct and len(correct_examples) < max_examples:
                    correct_examples.append(
                        {
                            "image": denormalize_image(images[i]),
                            "actual_label": class_names[targets_cpu[i]],
                            "predicted_label": class_names[preds_cpu[i]],
                            "confidence": float(confs_cpu[i]),
                        }
                    )
                elif not is_correct and len(incorrect_examples) < max_examples:
                    incorrect_examples.append(
                        {
                            "image": denormalize_image(images[i]),
                            "actual_label": class_names[targets_cpu[i]],
                            "predicted_label": class_names[preds_cpu[i]],
                            "confidence": float(confs_cpu[i]),
                        }
                    )

    if total == 0:
        raise ValueError("Test DataLoader yielded 0 samples.")

    test_loss = running_loss / total
    y_true = np.array(all_targets, dtype=np.int64)
    y_pred = np.array(all_preds, dtype=np.int64)
    confidences = np.array(all_confidences, dtype=np.float32)

    labels_idx = list(range(len(class_names)))
    test_accuracy = float(accuracy_score(y_true, y_pred))

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="weighted", zero_division=0
    )
    prec_cls, rec_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    report_str = classification_report(
        y_true, y_pred, labels=labels_idx, target_names=list(class_names), zero_division=0
    )

    per_class = [
        {
            "class_name": class_names[i],
            "precision": float(prec_cls[i]),
            "recall": float(rec_cls[i]),
            "f1_score": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }
        for i in labels_idx
    ]

    return {
        "num_samples": int(total),
        "test_loss": float(test_loss),
        "test_accuracy": test_accuracy,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_str,
        "correct_examples": correct_examples,
        "incorrect_examples": incorrect_examples,
        "confidences": confidences.tolist(),
        "is_correct": (y_true == y_pred).tolist(),
        "class_names": list(class_names),
    }


def save_evaluation_results(results: dict[str, Any], path: str | Path) -> Path:
    """Save JSON-serializable evaluation metrics (excluding raw image arrays) to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    serializable = {
        k: v
        for k, v in results.items()
        if k not in {"correct_examples", "incorrect_examples"}
    }
    serializable["correct_examples_summary"] = [
        {
            "actual_label": ex["actual_label"],
            "predicted_label": ex["predicted_label"],
            "confidence": ex["confidence"],
        }
        for ex in results.get("correct_examples", [])
    ]
    serializable["incorrect_examples_summary"] = [
        {
            "actual_label": ex["actual_label"],
            "predicted_label": ex["predicted_label"],
            "confidence": ex["confidence"],
        }
        for ex in results.get("incorrect_examples", [])
    ]

    with target.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    return target


def load_evaluation_results(path: str | Path) -> dict[str, Any] | None:
    """Load saved evaluation results JSON if available, otherwise return None."""
    target = Path(path)
    if not target.exists() or not target.is_file():
        return None
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved Cifar10CNN checkpoint on CIFAR-10 test set.")
    parser.add_argument("--checkpoint", type=str, default="models/best_cnn_cifar10.pt", help="Checkpoint path.")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset directory.")
    parser.add_argument("--output", type=str, default="models/evaluation_results.json", help="Output JSON path.")
    parser.add_argument("--batch-size", type=int, default=128, help="Evaluation batch size.")
    parser.add_argument("--device", type=str, default=None, help="Device override (cpu or cuda).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = ProjectConfig(
        batch_size=args.batch_size,
        data_dir=Path(args.data_dir),
        device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
    )
    device = resolve_device(cfg.device)
    model, _ = load_checkpoint(args.checkpoint, device=device)
    _, _, test_loader, _ = create_data_loaders(cfg, download=True)
    results = evaluate_model(model, test_loader, device=device)
    save_evaluation_results(results, args.output)
    print(
        f"Test Evaluation ({results['num_samples']} samples): "
        f"loss={results['test_loss']:.4f}, accuracy={results['test_accuracy']:.4f}, "
        f"macro_f1={results['f1_macro']:.4f}, weighted_f1={results['f1_weighted']:.4f}"
    )
    print(f"Saved evaluation results to {args.output}")
