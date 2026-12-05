"""Unit tests for the Cifar10CNN architecture and parameter inspection."""

from __future__ import annotations

import torch

from src.model import Cifar10CNN, count_parameters, get_architecture_summary


def test_model_forward_output_shape_and_batch_handling() -> None:
    model = Cifar10CNN(in_channels=3, num_classes=10, dropout=0.3)
    model.eval()

    for batch_size in (1, 4, 16):
        x = torch.randn(batch_size, 3, 32, 32)
        logits = model(x)
        assert logits.shape == (batch_size, 10)


def test_model_outputs_raw_logits_not_softmax() -> None:
    model = Cifar10CNN(in_channels=3, num_classes=10, dropout=0.3)
    model.eval()
    x = torch.randn(2, 3, 32, 32)
    logits = model(x)
    # Raw logits are not constrained to sum to 1.0 across classes.
    row_sums = logits.sum(dim=1)
    assert not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-3)


def test_count_parameters_and_architecture_summary() -> None:
    model = Cifar10CNN(in_channels=3, num_classes=10, dropout=0.3)
    total_params, trainable_params = count_parameters(model)

    assert total_params > 0
    assert total_params == trainable_params

    summary = get_architecture_summary(model, input_shape=(1, 3, 32, 32))
    assert len(summary) > 0
    assert summary[-1]["output_shape"] == (1, 10)
    assert sum(row["parameters"] for row in summary) == total_params
