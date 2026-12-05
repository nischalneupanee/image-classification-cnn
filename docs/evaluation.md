# Evaluation Methodology

This document describes the held-out test evaluation pipeline implemented in `src/evaluation.py`.

## Validation vs. Testing

- **Validation Set (`5,000` images)**: Used during training to monitor generalization, adjust the learning rate (`ReduceLROnPlateau`), and select the best checkpoint.
- **Held-Out Test Set (`10,000` images)**: Evaluated only after training and checkpoint selection are complete. Test metrics are never used to tune hyperparameters or select checkpoints.

## Computed Metrics

Using `scikit-learn` (`accuracy_score`, `precision_recall_fscore_support`, `confusion_matrix`, `classification_report`) and `torch.nn.CrossEntropyLoss`:

- **Test Loss**: Sample-weighted cross-entropy loss across all `10,000` test images.
- **Test Accuracy**: Overall fraction of correctly classified test images.
- **Macro-Averaged Precision, Recall, F1-Score**: Unweighted mean across all 10 classes (each class weighted equally).
- **Weighted-Averaged Precision, Recall, F1-Score**: Support-weighted mean across all 10 classes.
- **Per-Class Metrics**: Precision, recall, F1-score, and support for each of the 10 CIFAR-10 categories.
- **Confusion Matrix**: `10 × 10` matrix comparing true labels (rows) against predicted labels (columns).

## Confidence and Error Analysis

- **Prediction Confidence**: Softmax probability of the predicted class (`max(softmax(logits))`). Confidence reflects relative score concentration among the 10 classes and is **not** a guarantee of correctness.
- **Visual Inspection**: `evaluate_model` collects genuine correctly classified and misclassified test examples (with original denormalized image, true label, predicted label, and confidence) and records per-sample confidences for distribution plotting.

## Limitations

- Performance is bounded by `32 × 32` resolution and the 10-class CIFAR-10 taxonomy.
- Real-world photographs with different framing, lighting, or unseen object categories may produce unreliable predictions with high confidence.
