# Training Methodology

This document describes the data loading, preprocessing, augmentation, and training pipeline implemented in `src/data_loader.py`, `src/preprocessing.py`, and `src/training.py`.

## Dataset Loading and Splitting

- **Source**: `torchvision.datasets.CIFAR10` (60,000 `32 × 32` RGB images across 10 classes).
- **Split Policy**:
  - Original training pool (`50,000` images) is split deterministically using `torch.randperm` with `seed=42` and `val_fraction=0.10`:
    - **Training split**: `45,000` images
    - **Validation split**: `5,000` images
  - **Official test set**: `10,000` images, kept completely separate and never used during training or checkpoint selection.
- **Zero-Leakage Wrapper**: `TransformSubset` wraps the shared training pool with disjoint index lists so training and validation use different transformation pipelines without duplicating dataset memory.

## Image Preprocessing and Augmentation

CIFAR-10 channel statistics used for normalization:
- **Mean**: `(0.4914, 0.4822, 0.4465)`
- **Standard Deviation**: `(0.2470, 0.2435, 0.2616)`

- **Training transforms**:
  1. `RandomCrop(32, padding=4)`
  2. `RandomHorizontalFlip(p=0.5)`
  3. `ToTensor()`
  4. `Normalize(mean, std)`
- **Validation, Test, and Inference transforms** (deterministic):
  1. `Resize((32, 32))`
  2. `ToTensor()`
  3. `Normalize(mean, std)`

## Training Loop and Optimization

- **Loss Function**: `torch.nn.CrossEntropyLoss` on raw logits.
- **Optimizer**: `torch.optim.Adam` with default initial learning rate `0.001`.
- **Learning Rate Scheduler**: `ReduceLROnPlateau(mode="min", factor=0.5, patience=3)` monitoring validation loss.
- **Batch Size & Epochs**: Configurable (defaults: `batch_size=128`, `epochs=15`).
- **Metric Aggregation**: Epoch loss and accuracy are weighted by exact sample counts across batches (`total_loss / total_samples`, `total_correct / total_samples`).

## Checkpoint Selection and Reproducibility

- **Best Checkpoint Policy**: The model checkpoint (`models/best_cnn_cifar10.pt`) is saved whenever validation loss improves (`val_loss < best_val_loss`), with exact ties broken by higher validation accuracy.
- **Saved Artifacts**: State dictionary (`state_dict`), model config, training config, class names, normalization statistics, best validation metrics, epoch number, and full training history (`models/training_history.json`).
- **Reproducibility**: `set_seed(42)` initializes Python `random`, `PYTHONHASHSEED`, NumPy, and PyTorch CPU/CUDA generators with deterministic cuDNN settings.
