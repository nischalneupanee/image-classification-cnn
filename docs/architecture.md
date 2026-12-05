# CNN Architecture

This document describes the `Cifar10CNN` architecture implemented in `src/model.py`.

## Design Overview

`Cifar10CNN` is a custom three-block Convolutional Neural Network designed for `32 × 32` RGB images from CIFAR-10. It extracts hierarchical spatial features across three convolutional stages and classifies the resulting representation using a two-layer fully connected head.

## Layer-by-Layer Structure

- **Input**: `(N, 3, 32, 32)` normalized RGB image tensor.
- **Block 1** (`(N, 3, 32, 32) → (N, 32, 16, 16)`):
  - `Conv2d(3 → 32, kernel_size=3, padding=1)` + `ReLU`
  - `Conv2d(32 → 32, kernel_size=3, padding=1)` + `ReLU`
  - `MaxPool2d(kernel_size=2, stride=2)`
- **Block 2** (`(N, 32, 16, 16) → (N, 64, 8, 8)`):
  - `Conv2d(32 → 64, kernel_size=3, padding=1)` + `ReLU`
  - `Conv2d(64 → 64, kernel_size=3, padding=1)` + `ReLU`
  - `MaxPool2d(kernel_size=2, stride=2)`
- **Block 3** (`(N, 64, 8, 8) → (N, 128, 4, 4)`):
  - `Conv2d(64 → 128, kernel_size=3, padding=1)` + `ReLU`
  - `MaxPool2d(kernel_size=2, stride=2)`
- **Classifier** (`(N, 128, 4, 4) → (N, 10)`):
  - `Flatten()` → `(N, 2048)`
  - `Linear(2048 → 256)` + `ReLU`
  - `Dropout(p=0.3)`
  - `Linear(256 → 10)`

## Core Building Blocks

- **Convolution (`Conv2d`)**: Applies learnable `3 × 3` spatial filters with `padding=1` to preserve height and width before pooling. Early blocks capture edges and color contrasts; deeper blocks capture textures and object parts.
- **ReLU Activation (`ReLU`)**: Applies `max(0, x)` element-wise, introducing non-linearity without vanishing gradients in positive activations.
- **Max Pooling (`MaxPool2d`)**: Downsamples feature maps by taking the maximum value in each `2 × 2` window, reducing spatial dimensions by half at each block and adding local translation invariance.
- **Flattening (`Flatten`)**: Converts the `128 × 4 × 4` spatial tensor into a `2,048`-dimensional feature vector.
- **Fully Connected Layers & Dropout**: Combines global features into a `256`-unit hidden layer regularized with `Dropout(p=0.3)` during training, followed by a `10`-unit linear projection.

## Output Logits vs. Softmax Inference

`Cifar10CNN.forward()` returns **raw unnormalized logits** of shape `(N, 10)` and intentionally omits Softmax. During training, `torch.nn.CrossEntropyLoss` combines `LogSoftmax` and `NLLLoss` internally for numerical stability. During single-image inference (`src/prediction.py`) and evaluation (`src/evaluation.py`), `torch.softmax(logits, dim=1)` is applied outside the model to obtain class probabilities summing to `1.0`.
