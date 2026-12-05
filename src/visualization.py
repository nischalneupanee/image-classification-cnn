"""Reusable Matplotlib and Seaborn visualization helpers."""

from __future__ import annotations

import math
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import seaborn as sns

from src.config import CIFAR10_CLASSES

sns.set_theme(style="whitegrid")


def plot_sample_grid(
    samples: Sequence[tuple[np.ndarray, str, int]],
    cols: int = 5,
    title: str = "CIFAR-10 Sample Images",
) -> Figure:
    """Plot a grid of sample images with their ground-truth class labels."""
    count = len(samples)
    if count == 0:
        raise ValueError("Cannot plot an empty sample list.")

    cols = max(1, min(cols, count))
    rows = math.ceil(count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_arr):
        if idx < count:
            img, label_name, _ = samples[idx]
            ax.imshow(img)
            ax.set_title(label_name, fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_class_distribution(
    distribution: dict[str, int],
    title: str = "Class Distribution",
) -> Figure:
    """Plot a bar chart of sample counts per class."""
    classes = list(distribution.keys())
    counts = list(distribution.values())

    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.bar(classes, counts, color="#2563eb", edgecolor="#1e40af", alpha=0.9)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Class", fontsize=11)
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.tick_params(axis="x", rotation=30)

    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    return fig


def plot_loss_curves(history: dict[str, Sequence[float]]) -> Figure:
    """Plot training and validation loss curves across epochs."""
    epochs = history.get("epoch") or list(range(1, len(history.get("train_loss", [])) + 1))
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(epochs, train_loss, marker="o", linewidth=2, label="Training Loss", color="#2563eb")
    ax.plot(epochs, val_loss, marker="s", linewidth=2, label="Validation Loss", color="#dc2626")
    ax.set_title("Training and Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def plot_accuracy_curves(history: dict[str, Sequence[float]]) -> Figure:
    """Plot training and validation accuracy curves across epochs."""
    epochs = history.get("epoch") or list(range(1, len(history.get("train_acc", [])) + 1))
    train_acc = [v * 100.0 for v in history.get("train_acc", [])]
    val_acc = [v * 100.0 for v in history.get("val_acc", [])]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(epochs, train_acc, marker="o", linewidth=2, label="Training Accuracy", color="#059669")
    ax.plot(epochs, val_acc, marker="s", linewidth=2, label="Validation Accuracy", color="#d97706")
    ax.set_title("Training and Validation Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 100)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]] | np.ndarray,
    class_names: Sequence[str] = CIFAR10_CLASSES,
    title: str = "Test Set Confusion Matrix",
) -> Figure:
    """Plot an annotated confusion matrix heatmap."""
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return fig


def plot_per_class_metrics(per_class_metrics: Sequence[dict[str, Any]]) -> Figure:
    """Plot grouped bar chart of per-class precision, recall, and F1-score."""
    classes = [row["class_name"] for row in per_class_metrics]
    precision = [row["precision"] for row in per_class_metrics]
    recall = [row["recall"] for row in per_class_metrics]
    f1 = [row["f1_score"] for row in per_class_metrics]

    x = np.arange(len(classes))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - width, precision, width, label="Precision", color="#2563eb")
    ax.bar(x, recall, width, label="Recall", color="#059669")
    ax.bar(x + width, f1, width, label="F1-Score", color="#7c3aed")

    ax.set_title("Per-Class Test Performance", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def plot_prediction_examples(
    examples: Sequence[dict[str, Any]],
    cols: int = 4,
    title: str = "Prediction Examples",
) -> Figure:
    """Plot a grid of test images with actual label, predicted label, and confidence."""
    count = len(examples)
    if count == 0:
        raise ValueError("No prediction examples provided to plot.")

    cols = max(1, min(cols, count))
    rows = math.ceil(count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.8))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_arr):
        if idx < count:
            ex = examples[idx]
            ax.imshow(ex["image"])
            is_match = ex["actual_label"] == ex["predicted_label"]
            color = "#059669" if is_match else "#dc2626"
            ax.set_title(
                f"True: {ex['actual_label']}\nPred: {ex['predicted_label']} ({ex['confidence']:.1%})",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_confidence_distribution(
    confidences: Sequence[float],
    is_correct: Sequence[bool],
    title: str = "Prediction Confidence Distribution",
) -> Figure:
    """Compare confidence distributions for correct vs. incorrect test predictions."""
    conf_arr = np.asarray(confidences, dtype=np.float32)
    corr_arr = np.asarray(is_correct, dtype=bool)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    if np.any(corr_arr):
        ax.hist(
            conf_arr[corr_arr],
            bins=20,
            range=(0.0, 1.0),
            alpha=0.7,
            label="Correct Predictions",
            color="#059669",
        )
    if np.any(~corr_arr):
        ax.hist(
            conf_arr[~corr_arr],
            bins=20,
            range=(0.0, 1.0),
            alpha=0.7,
            label="Incorrect Predictions",
            color="#dc2626",
        )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Softmax Confidence", fontsize=11)
    ax.set_ylabel("Number of Test Images", fontsize=11)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def plot_prediction_probabilities(
    probabilities: dict[str, float],
    title: str = "Class Probability Distribution",
) -> Figure:
    """Plot a horizontal bar chart of predicted probabilities across all 10 classes."""
    sorted_items = sorted(probabilities.items(), key=lambda item: item[1], reverse=False)
    labels = [item[0] for item in sorted_items]
    values = [item[1] * 100.0 for item in sorted_items]

    colors = ["#94a3b8"] * len(labels)
    if colors:
        colors[-1] = "#2563eb"

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.barh(labels, values, color=colors)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Probability (%)", fontsize=11)
    ax.set_xlim(0, 108)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    return fig
