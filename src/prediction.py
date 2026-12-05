"""Single-image inference pipeline for CIFAR-10 CNN."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

from PIL import Image
import torch

from src.config import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD, resolve_device
from src.model import Cifar10CNN
from src.model_persistence import load_checkpoint
from src.preprocessing import preprocess_image


@dataclass(frozen=True)
class PredictionResult:
    """Structured output of single-image CNN inference."""

    predicted_class: str
    predicted_index: int
    confidence: float
    probabilities: dict[str, float]
    top_predictions: list[tuple[str, float]]


def predict_image(
    image: Image.Image | str | Path,
    model: Cifar10CNN,
    device: torch.device | str | None = None,
    class_names: Sequence[str] = CIFAR10_CLASSES,
    image_size: int = 32,
    mean: Sequence[float] = CIFAR10_MEAN,
    std: Sequence[float] = CIFAR10_STD,
    top_k: int = 3,
) -> PredictionResult:
    """Run deterministic preprocessing and CNN inference on a single image."""
    target_device = device if isinstance(device, torch.device) else resolve_device(device)
    model.to(target_device)
    model.eval()

    tensor = preprocess_image(image=image, image_size=image_size, mean=mean, std=std)
    tensor = tensor.to(target_device)

    with torch.inference_mode():
        logits = model(tensor)

    if logits.ndim != 2 or logits.shape != (1, len(class_names)):
        raise ValueError(
            f"Expected logits shape (1, {len(class_names)}), got {tuple(logits.shape)}."
        )

    probs_tensor = torch.softmax(logits, dim=1).squeeze(0).detach().cpu()
    probs_list = [float(p) for p in probs_tensor.tolist()]

    if not all(math.isfinite(p) for p in probs_list):
        raise RuntimeError("Model produced non-finite probability values.")
    if any(p < -1e-6 or p > 1.0 + 1e-6 for p in probs_list):
        raise RuntimeError("Model produced probabilities outside [0, 1].")

    prob_sum = sum(probs_list)
    if not math.isclose(prob_sum, 1.0, rel_tol=1e-3, abs_tol=1e-3):
        raise RuntimeError(f"Class probabilities sum to {prob_sum:.6f} instead of 1.0.")

    best_idx = int(torch.argmax(probs_tensor).item())
    best_class = class_names[best_idx]
    best_conf = probs_list[best_idx]

    probabilities = {class_names[i]: probs_list[i] for i in range(len(class_names))}
    sorted_preds = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    k = max(1, min(top_k, len(class_names)))

    return PredictionResult(
        predicted_class=best_class,
        predicted_index=best_idx,
        confidence=best_conf,
        probabilities=probabilities,
        top_predictions=sorted_preds[:k],
    )


def predict_from_checkpoint(
    image: Image.Image | str | Path,
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
    top_k: int = 3,
) -> PredictionResult:
    """Load a saved checkpoint and classify a single image."""
    model, payload = load_checkpoint(checkpoint_path, device=device)
    model_cfg = payload.get("model_config", {})
    norm_cfg = payload.get("normalization", {})
    class_names = payload.get("class_names", list(CIFAR10_CLASSES))

    return predict_image(
        image=image,
        model=model,
        device=device,
        class_names=class_names,
        image_size=int(model_cfg.get("image_size", 32)),
        mean=norm_cfg.get("mean", CIFAR10_MEAN),
        std=norm_cfg.get("std", CIFAR10_STD),
        top_k=top_k,
    )
