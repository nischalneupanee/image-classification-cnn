"""Custom Convolutional Neural Network architecture for CIFAR-10 image classification."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class Cifar10CNN(nn.Module):
    """Three-block Convolutional Neural Network for 32x32 RGB image classification.

    Produces raw class logits (no Softmax in ``forward``) so it pairs directly
    with ``torch.nn.CrossEntropyLoss``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.dropout_rate = dropout

        # Block 1: (N, 3, 32, 32) -> (N, 32, 16, 16)
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Block 2: (N, 32, 16, 16) -> (N, 64, 8, 8)
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Block 3: (N, 64, 8, 8) -> (N, 128, 4, 4)
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Classifier: (N, 128 * 4 * 4) -> (N, 256) -> (N, num_classes)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize convolutional and linear layers with Kaiming initialization for ReLU."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits for a batch of (N, 3, 32, 32) images."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        logits = self.classifier(x)
        return logits


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total_parameters, trainable_parameters)`` for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def get_architecture_summary(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 32, 32),
) -> list[dict[str, Any]]:
    """Inspect layer names, input/output shapes, and parameter counts via a live forward pass."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dummy_input = torch.zeros(input_shape, device=device)

    summary_rows: list[dict[str, Any]] = []
    hooks = []

    def _register_hook(name: str, layer: nn.Module) -> None:
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            in_shape = tuple(inputs[0].shape) if inputs else ()
            out_shape = tuple(output.shape) if isinstance(output, torch.Tensor) else ()
            params = sum(p.numel() for p in layer.parameters())
            trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
            summary_rows.append(
                {
                    "layer_name": name,
                    "layer_type": layer.__class__.__name__,
                    "input_shape": in_shape,
                    "output_shape": out_shape,
                    "parameters": int(params),
                    "trainable_parameters": int(trainable),
                }
            )

        hooks.append(layer.register_forward_hook(_hook))

    for name, module in model.named_modules():
        if len(list(module.children())) == 0 and name:
            _register_hook(name, module)

    try:
        with torch.inference_mode():
            _ = model(dummy_input)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)

    return summary_rows
