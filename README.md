# Image Classification with Convolutional Neural Networks

An end-to-end PyTorch image classification system built on the **CIFAR-10** benchmark dataset, featuring a custom three-block Convolutional Neural Network (`Cifar10CNN`), reproducible data splitting and augmentation, checkpoint persistence, held-out test evaluation, automated Pytest coverage, and a seven-section interactive Streamlit dashboard.

---

## Overview

This project implements a complete deep learning computer vision workflow from raw `32 × 32` RGB pixels to calibrated class probability predictions across ten object categories. Every stage—data loading, preprocessing, model training, validation-based checkpoint selection, held-out test evaluation, and single-image inference—is modularized in `src/` and exposed through both CLI entry points and an interactive Streamlit web application (`app.py`).

### Problem Statement

Given an input `32 × 32` RGB image, classify it into one of ten mutually exclusive object categories:

| Index | Class | Index | Class |
| :--- | :--- | :--- | :--- |
| 0 | Airplane | 5 | Dog |
| 1 | Automobile | 6 | Frog |
| 2 | Bird | 7 | Horse |
| 3 | Cat | 8 | Ship |
| 4 | Deer | 9 | Truck |

### Objectives

- Build a clean, readable custom CNN in PyTorch without relying on external classification APIs or pre-trained weights.
- Enforce strict separation between training (`45,000`), validation (`5,000`), and official held-out test (`10,000`) splits with zero data leakage.
- Persist model weights (`state_dict`) and full configuration metadata safely for CPU and CUDA inference.
- Provide comprehensive evaluation metrics (accuracy, macro/weighted precision, recall, F1-score, confusion matrix, and confidence analysis).
- Deliver an interactive Streamlit dashboard and automated Pytest suite.

### Key Features

- **Custom PyTorch CNN**: 3 convolutional blocks + 2-layer MLP classifier (`666,538` trainable parameters).
- **Reproducible Pipeline**: Deterministic seeding across Python, NumPy, and PyTorch (`seed=42`).
- **Safe Model Persistence**: `state_dict` checkpoints with `weights_only=True` support, architecture validation, and device mapping.
- **Interactive Streamlit Dashboard**: 7 sections covering Overview, Dataset Explorer, CNN Architecture, Training Dashboard, Model Evaluation, Image Prediction, and Model Information.
- **Automated Testing**: 27 Pytest tests covering data loading, preprocessing, model forward passes, training, evaluation, prediction, persistence, and Streamlit navigation.

---

## Dataset Information & Attribution

- **Dataset**: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Canadian Institute For Advanced Research), loaded via `torchvision.datasets.CIFAR10`.
- **Attribution**: Collected by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton. This project does not claim authorship of the dataset.
- **Total Images**: `60,000` color images (`32 × 32 × 3` RGB) across `10` balanced classes (`6,000` images per class).
- **Dataset Splitting**:
  - **Training Split**: `45,000` images (90% of the 50,000 training pool, reproducible split with `seed=42`).
  - **Validation Split**: `5,000` images (10% of the 50,000 training pool, disjoint indices via `TransformSubset`).
  - **Official Test Split**: `10,000` images (completely held out from training and checkpoint selection).

### Image Preprocessing & Data Augmentation

Channel normalization uses the standard CIFAR-10 statistics:
- **Mean**: `(0.4914, 0.4822, 0.4465)`
- **Standard Deviation**: `(0.2470, 0.2435, 0.2616)`

- **Training Pipeline**: `RandomCrop(32, padding=4)` → `RandomHorizontalFlip(p=0.5)` → `ToTensor()` → `Normalize(mean, std)`.
- **Validation, Test & Inference Pipeline**: `Resize((32, 32))` → `ToTensor()` → `Normalize(mean, std)` (deterministic, no random augmentation).

---

## CNN Architecture

`Cifar10CNN` (defined in [src/model.py](src/model.py)) processes `(N, 3, 32, 32)` tensors through three convolutional stages and a fully connected classifier (`666,538` total and trainable parameters):

| Stage | Layers | Output Shape |
| :--- | :--- | :--- |
| **Input** | Normalized RGB image | `(N, 3, 32, 32)` |
| **Block 1** | `Conv2d(3→32, 3×3, pad=1)` → `ReLU` → `Conv2d(32→32, 3×3, pad=1)` → `ReLU` → `MaxPool2d(2)` | `(N, 32, 16, 16)` |
| **Block 2** | `Conv2d(32→64, 3×3, pad=1)` → `ReLU` → `Conv2d(64→64, 3×3, pad=1)` → `ReLU` → `MaxPool2d(2)` | `(N, 64, 8, 8)` |
| **Block 3** | `Conv2d(64→128, 3×3, pad=1)` → `ReLU` → `MaxPool2d(2)` | `(N, 128, 4, 4)` |
| **Classifier** | `Flatten` → `Linear(2048→256)` → `ReLU` → `Dropout(0.3)` → `Linear(256→10)` | `(N, 10)` |

- **Convolution**: Slides learnable `3 × 3` filters across spatial neighborhoods to extract edges, textures, and object parts.
- **ReLU**: Applies `max(0, x)` non-linearity to learn complex visual decision boundaries.
- **Pooling (`MaxPool2d`)**: Downsamples spatial dimensions by `2 × 2`, reducing computation and adding local translation invariance.
- **Fully Connected Layers & Dropout**: Combines flattened spatial features into a 256-unit representation with `Dropout(p=0.3)` regularization, outputting `10` raw logits. Softmax is applied only during evaluation and inference.

For a deeper breakdown, see [docs/architecture.md](docs/architecture.md).

---

## Training & Evaluation Methodology

- **Training** ([docs/training.md](docs/training.md)): Mini-batch training (`batch_size=128`) with `CrossEntropyLoss` on raw logits, `Adam` optimizer (`lr=0.001`), and `ReduceLROnPlateau` scheduler (`factor=0.5`, `patience=3`). The best checkpoint (`models/best_cnn_cifar10.pt`) is selected by lowest validation loss (breaking exact ties by higher validation accuracy).
- **Evaluation** ([docs/evaluation.md](docs/evaluation.md)): Final performance is measured once on the untouched `10,000`-image official CIFAR-10 test set using `scikit-learn` and PyTorch.

---

## Experimental Results

Verified run executed with default configuration (`epochs=15`, `batch_size=128`, `learning_rate=0.001`, `seed=42`, `dropout=0.3`) on an **NVIDIA GeForce RTX 4060 Laptop GPU** (`cuda`, PyTorch `2.15.0+cu132`, total training time `66.69s`):

### Training & Validation Summary

- **Best Checkpoint Epoch**: `15 / 15`
- **Training Loss (Epoch 15)**: `0.5376` | **Training Accuracy**: `81.21%`
- **Validation Loss (Epoch 15)**: `0.5258` | **Validation Accuracy**: `82.38%`

### Held-Out Test Set Results (`10,000` images)

| Metric | Value |
| :--- | :--- |
| **Test Loss** | `0.5407` |
| **Test Accuracy** | `81.64%` |
| **Macro Precision** | `81.92%` |
| **Macro Recall** | `81.64%` |
| **Macro F1-Score** | `81.53%` |
| **Weighted F1-Score** | `81.53%` |

#### Per-Class Test Performance

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Airplane | 0.8186 | 0.8350 | 0.8267 | 1,000 |
| Automobile | 0.9341 | 0.9070 | 0.9203 | 1,000 |
| Bird | 0.8371 | 0.6370 | 0.7235 | 1,000 |
| Cat | 0.6591 | 0.7000 | 0.6790 | 1,000 |
| Deer | 0.7611 | 0.8220 | 0.7904 | 1,000 |
| Dog | 0.7873 | 0.6960 | 0.7389 | 1,000 |
| Frog | 0.7636 | 0.9110 | 0.8308 | 1,000 |
| Horse | 0.8624 | 0.8650 | 0.8637 | 1,000 |
| Ship | 0.8739 | 0.9080 | 0.8906 | 1,000 |
| Truck | 0.8946 | 0.8830 | 0.8888 | 1,000 |

---

## Installation & Setup

### Hardware & Environment Requirements

- **Python**: `3.10` or newer (tested on Python `3.12.3`).
- **Compute**: Runs on CPU-only systems; automatically uses CUDA when a compatible NVIDIA GPU is available.

### 1. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install PyTorch & Dependencies

Select the PyTorch installation command matching your CPU or CUDA version from the official selector:
[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

Then install the remaining dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Usage

### Dataset Download & Training

CIFAR-10 downloads automatically to `data/` on first run:

```bash
python -m src.training --epochs 15 --batch-size 128 --lr 0.001
```

Outputs:
- Best checkpoint: `models/best_cnn_cifar10.pt`
- Training history: `models/training_history.json`

### Held-Out Test Evaluation

```bash
python -m src.evaluation --checkpoint models/best_cnn_cifar10.pt --output models/evaluation_results.json
```

### Single-Image Prediction (Python)

```python
from src.prediction import predict_from_checkpoint

result = predict_from_checkpoint("path/to/image.png", "models/best_cnn_cifar10.pt")
print(result.predicted_class, f"{result.confidence:.2%}")
```

### Interactive Streamlit Dashboard

```bash
streamlit run app.py
```

The application opens with seven sections: **Overview**, **Dataset Explorer**, **CNN Architecture**, **Training Dashboard**, **Model Evaluation**, **Image Prediction**, and **Model Information**.

---

## Testing

Run the automated Pytest suite:

```bash
pytest -v
```

---

## Repository Structure

```text
├── app.py                      # Seven-section Streamlit dashboard
├── pyproject.toml              # Pytest configuration
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
├── README.md                   # Project documentation
├── docs/
│   ├── architecture.md         # CNN architecture details
│   ├── evaluation.md           # Evaluation methodology and metrics
│   └── training.md             # Data splitting, augmentation, and training loop
├── notebooks/
│   └── exploration.ipynb       # Interactive dataset & architecture exploration
├── src/
│   ├── __init__.py
│   ├── config.py               # Central configuration and seeding utilities
│   ├── data_loader.py          # CIFAR-10 loading and reproducible train/val/test split
│   ├── evaluation.py           # Held-out test evaluation and metric export
│   ├── model.py                # Cifar10CNN architecture and parameter summary
│   ├── model_persistence.py    # Safe state_dict checkpoint saving and loading
│   ├── prediction.py           # Single-image preprocessing and inference
│   ├── preprocessing.py        # Normalization, augmentation, and image validation
│   ├── training.py             # Epoch loops, ReduceLROnPlateau, and checkpointing
│   └── visualization.py        # Matplotlib/Seaborn plotting helpers
├── tests/
│   ├── test_app.py
│   ├── test_data_loader.py
│   ├── test_evaluation.py
│   ├── test_model.py
│   ├── test_persistence.py
│   ├── test_prediction.py
│   ├── test_preprocessing.py
│   └── test_training.py
├── data/                       # CIFAR-10 storage (git-ignored)
├── models/                     # Saved checkpoints & JSON metrics (git-ignored)
└── screenshots/                # Application screenshots (if captured)
```

---

## Limitations & Future Improvements

### Limitations

- **Domain & Resolution**: Trained exclusively on `32 × 32` CIFAR-10 images across ten fixed categories; real-world high-resolution photographs or unseen object classes may be misclassified.
- **Model Capacity**: A lightweight 3-block CNN prioritizes fast training and laptop/CPU accessibility over ImageNet-scale accuracy.
- **Confidence Calibration**: Softmax probabilities indicate relative preference among the ten classes, not a guarantee of correctness.

### Future Improvements

- Add `BatchNorm2d` layers after convolutions for faster convergence and stronger regularization.
- Explore residual connections, Cutout/RandAugment, or cosine annealing learning-rate schedules.
- Apply temperature scaling on the validation set to calibrate output probabilities.

---

## License

This project is licensed under the [MIT License](LICENSE).
