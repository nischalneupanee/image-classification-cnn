"""Unit tests for held-out test set evaluation and metric persistence."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation import evaluate_model, load_evaluation_results, save_evaluation_results
from src.model import Cifar10CNN


def test_evaluate_model_metrics_and_confusion_matrix_dimensions() -> None:
    torch.manual_seed(11)
    x = torch.randn(40, 3, 32, 32)
    y = torch.arange(40) % 10
    loader = DataLoader(TensorDataset(x, y), batch_size=10, shuffle=False)

    model = Cifar10CNN()
    results = evaluate_model(model, loader, device="cpu", max_examples=5)

    assert results["num_samples"] == 40
    assert results["test_loss"] > 0.0
    assert 0.0 <= results["test_accuracy"] <= 1.0
    assert 0.0 <= results["f1_macro"] <= 1.0
    assert 0.0 <= results["f1_weighted"] <= 1.0
    assert len(results["per_class"]) == 10
    assert len(results["confusion_matrix"]) == 10
    assert all(len(row) == 10 for row in results["confusion_matrix"])
    assert sum(sum(row) for row in results["confusion_matrix"]) == 40


def test_save_and_load_evaluation_results(tmp_path: Path) -> None:
    torch.manual_seed(12)
    x = torch.randn(20, 3, 32, 32)
    y = torch.arange(20) % 10
    loader = DataLoader(TensorDataset(x, y), batch_size=10, shuffle=False)

    model = Cifar10CNN()
    results = evaluate_model(model, loader, device="cpu", max_examples=3)
    out_path = tmp_path / "eval.json"
    save_evaluation_results(results, out_path)

    loaded = load_evaluation_results(out_path)
    assert loaded is not None
    assert loaded["num_samples"] == 20
    assert loaded["test_accuracy"] == results["test_accuracy"]
    assert len(loaded["per_class"]) == 10
