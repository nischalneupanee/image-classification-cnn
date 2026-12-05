"""Interactive Streamlit application for CIFAR-10 CNN image classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch

from src.config import (
    CIFAR10_CLASSES,
    CIFAR10_MEAN,
    CIFAR10_STD,
    ProjectConfig,
    resolve_device,
)
from src.data_loader import (
    create_data_loaders,
    get_class_distribution,
    get_sample_images,
    load_cifar10_datasets,
    split_train_val_indices,
)
from src.evaluation import (
    evaluate_model,
    load_evaluation_results,
    save_evaluation_results,
)
from src.model import Cifar10CNN, count_parameters, get_architecture_summary
from src.model_persistence import load_checkpoint
from src.prediction import predict_image
from src.training import load_training_history, train_model
from src.visualization import (
    plot_accuracy_curves,
    plot_class_distribution,
    plot_confidence_distribution,
    plot_confusion_matrix,
    plot_loss_curves,
    plot_per_class_metrics,
    plot_prediction_examples,
    plot_prediction_probabilities,
    plot_sample_grid,
)

SECTIONS = [
    "Overview",
    "Dataset Explorer",
    "CNN Architecture",
    "Training Dashboard",
    "Model Evaluation",
    "Image Prediction",
    "Model Information",
]

LIMITATION_NOTICE = (
    "This classifier was trained on CIFAR-10, a dataset of small 32 × 32 images "
    "belonging to ten specific categories. Predictions on arbitrary real-world "
    "photographs may be unreliable because their appearance, backgrounds, "
    "resolution, and distribution can differ substantially from the training data."
)


@st.cache_resource(show_spinner="Loading CIFAR-10 dataset...")
def get_cached_datasets(data_dir: str = "data"):
    """Load and cache raw CIFAR-10 train and test datasets."""
    return load_cifar10_datasets(data_dir=data_dir, download=True)


@st.cache_resource(show_spinner="Loading trained model checkpoint...")
def get_cached_model(checkpoint_path: str, mtime: float):
    """Load and cache the trained model checkpoint (invalidated when file mtime changes)."""
    device = resolve_device()
    return load_checkpoint(checkpoint_path, device=device)


def get_checkpoint_if_available(config: ProjectConfig) -> tuple[Cifar10CNN, dict[str, Any]] | None:
    """Return the cached model and metadata if a checkpoint exists, else None."""
    ckpt = config.checkpoint_path
    if not ckpt.exists() or not ckpt.is_file():
        return None
    return get_cached_model(str(ckpt), ckpt.stat().st_mtime)


def _render_fig(fig: plt.Figure) -> None:
    """Display a Matplotlib figure in Streamlit and close it to prevent memory leaks."""
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_overview(config: ProjectConfig) -> None:
    """Section 1: Project overview, dataset summary, and current metrics."""
    st.title("Image Classification with Convolutional Neural Networks")
    st.markdown(
        "A PyTorch-based image classification system trained on **CIFAR-10** using a "
        "custom three-block Convolutional Neural Network, complete with reproducible "
        "training, held-out test evaluation, and interactive single-image inference."
    )

    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        st.subheader("Problem Statement")
        st.write(
            "Automatically classify 32 × 32 RGB images into one of ten object categories "
            "by learning hierarchical spatial features—from low-level edges and textures "
            "to high-level object parts—directly from pixel intensities."
        )
        st.subheader("Supported CIFAR-10 Classes")
        class_cols = st.columns(2)
        for idx, name in enumerate(CIFAR10_CLASSES):
            class_cols[idx % 2].markdown(f"- **{idx}**: {name}")

    with col_right:
        st.subheader("Dataset & Architecture Snapshot")
        model = Cifar10CNN(
            in_channels=config.in_channels,
            num_classes=config.num_classes,
            dropout=config.dropout,
        )
        total_params, trainable_params = count_parameters(model)
        st.markdown(
            f"""
            - **Dataset**: CIFAR-10 (60,000 images: 45,000 train / 5,000 val / 10,000 test)
            - **Input Shape**: `3 × 32 × 32` (RGB)
            - **Architecture**: 3 Convolutional Blocks + 2-Layer MLP Classifier
            - **Trainable Parameters**: `{trainable_params:,}` (Total: `{total_params:,}`)
            - **Compute Device**: `{resolve_device(config.device)}`
            """
        )

    st.divider()
    st.subheader("Latest Recorded Metrics")

    history_data = load_training_history(config.history_path)
    eval_data = load_evaluation_results(config.evaluation_path)

    if history_data is None and not config.checkpoint_path.exists():
        st.info(
            "No trained model checkpoint or training history found yet. "
            "Navigate to the **Training Dashboard** section to train the CNN."
        )

    m1, m2, m3, m4 = st.columns(4)
    if history_data and "history" in history_data and history_data["history"].get("train_acc"):
        hist = history_data["history"]
        best_ep = int(history_data.get("best_epoch", len(hist["train_acc"])))
        idx = max(0, min(best_ep - 1, len(hist["train_acc"]) - 1))
        m1.metric("Best-Epoch Train Acc", f"{hist['train_acc'][idx]:.2%}")
        m2.metric("Best Val Accuracy", f"{history_data['best_val_acc']:.2%}")
        m3.metric("Best Val Loss", f"{history_data['best_val_loss']:.4f}")
    else:
        m1.metric("Best-Epoch Train Acc", "Not yet available")
        m2.metric("Best Val Accuracy", "Not yet available")
        m3.metric("Best Val Loss", "Not yet available")

    if eval_data is not None:
        m4.metric("Held-Out Test Acc", f"{eval_data['test_accuracy']:.2%}")
    else:
        m4.metric("Held-Out Test Acc", "Not yet available")


def render_dataset_explorer(config: ProjectConfig) -> None:
    """Section 2: Interactive CIFAR-10 dataset explorer."""
    st.title("Dataset Explorer")
    st.markdown(
        "Inspect genuine samples from the CIFAR-10 dataset, verify the reproducible "
        "train/validation/test split, and review preprocessing and augmentation details."
    )

    try:
        train_pool, test_dataset = get_cached_datasets(str(config.data_dir))
    except Exception as exc:
        st.error(f"Unable to load CIFAR-10 dataset: {exc}")
        return

    train_indices, val_indices = split_train_val_indices(
        num_samples=len(train_pool),
        val_fraction=config.val_fraction,
        seed=config.seed,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Images", f"{len(train_pool) + len(test_dataset):,}")
    c2.metric("Training Split", f"{len(train_indices):,}")
    c3.metric("Validation Split", f"{len(val_indices):,}")
    c4.metric("Official Test Split", f"{len(test_dataset):,}")

    st.subheader("Sample Images from CIFAR-10")
    col_ctrl1, col_ctrl2 = st.columns([1, 1])
    split_choice = col_ctrl1.selectbox("Dataset Split", ["Training Pool", "Official Test Set"])
    sample_seed = col_ctrl2.number_input("Sample Seed", min_value=0, max_value=9999, value=42, step=1)
    selected_ds = train_pool if split_choice == "Training Pool" else test_dataset

    samples = get_sample_images(selected_ds, num_samples=10, seed=int(sample_seed))
    _render_fig(plot_sample_grid(samples, cols=5, title=f"Sample Images ({split_choice})"))

    st.subheader("Class Distribution")
    dist_choice = st.radio(
        "Show class distribution for:",
        ["Training Split (45,000)", "Validation Split (5,000)", "Official Test Set (10,000)"],
        horizontal=True,
    )
    if dist_choice.startswith("Training"):
        dist = get_class_distribution(train_pool, indices=train_indices)
    elif dist_choice.startswith("Validation"):
        dist = get_class_distribution(train_pool, indices=val_indices)
    else:
        dist = get_class_distribution(test_dataset)
    _render_fig(plot_class_distribution(dist, title=f"Class Distribution — {dist_choice}"))

    st.subheader("Image Specifications, Normalization & Augmentation")
    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.markdown(
            f"""
            **Image & Channel Properties**
            - **Resolution**: `{config.image_size} × {config.image_size}` pixels
            - **Color Space**: RGB (`{config.in_channels}` channels)
            - **Channel Mean**: `{CIFAR10_MEAN}`
            - **Channel Std**: `{CIFAR10_STD}`
            """
        )
    with info_col2:
        st.markdown(
            """
            **Transformation Pipelines**
            - **Training**: `RandomCrop(32, padding=4)` → `RandomHorizontalFlip(p=0.5)` → `ToTensor()` → `Normalize(mean, std)`
            - **Validation & Test**: `Resize((32, 32))` → `ToTensor()` → `Normalize(mean, std)` (deterministic, no random augmentation)
            """
        )


def render_architecture(config: ProjectConfig) -> None:
    """Section 3: CNN architecture table, parameter counts, and conceptual guide."""
    st.title("CNN Architecture")
    st.markdown(
        "Layer-by-layer inspection of `Cifar10CNN`, computed dynamically from a live "
        "forward pass on a `(1, 3, 32, 32)` tensor."
    )

    model = Cifar10CNN(
        in_channels=config.in_channels,
        num_classes=config.num_classes,
        dropout=config.dropout,
    )
    total_params, trainable_params = count_parameters(model)
    summary_rows = get_architecture_summary(model, input_shape=(1, 3, config.image_size, config.image_size))

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Parameters", f"{total_params:,}")
    m2.metric("Trainable Parameters", f"{trainable_params:,}")
    m3.metric("Output Logits", f"{config.num_classes}")

    df = pd.DataFrame(summary_rows)
    df["input_shape"] = df["input_shape"].apply(str)
    df["output_shape"] = df["output_shape"].apply(str)
    df["parameters"] = df["parameters"].apply(lambda x: f"{x:,}")
    df["trainable_parameters"] = df["trainable_parameters"].apply(lambda x: f"{x:,}")
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("How the Network Processes Pixels into Predictions")
    st.markdown(
        """
        1. **Convolutional Layers (`Conv2d`)**: Slide learnable `3 × 3` filters (with padding 1 to preserve spatial size) across the image to detect local patterns—edges and color gradients in Block 1, textures and shapes in Block 2, and higher-level object parts in Block 3.
        2. **ReLU Activation (`ReLU`)**: Applies `max(0, x)` element-wise, introducing non-linearity so the network can learn complex visual boundaries.
        3. **Max Pooling (`MaxPool2d`)**: Downsamples each feature map by `2 × 2`, halving height and width (`32 → 16 → 8 → 4`) to reduce computation and add local translation invariance.
        4. **Flattening (`Flatten`)**: Reshapes the final `128 × 4 × 4` feature volume into a `2,048`-dimensional vector.
        5. **Fully Connected Layers & Dropout (`Linear`, `Dropout`)**: Combines spatial features into a `256`-unit hidden representation with `Dropout(p=0.3)` regularization, then projects to `10` raw **output logits** (one per class). Softmax is applied only during inference/probability inspection, not inside `forward()`.
        """
    )


def render_training_dashboard(config: ProjectConfig) -> None:
    """Section 4: Configurable training launcher, live progress, and training curves."""
    st.title("Training Dashboard")
    st.markdown(
        "Configure hyperparameters and train `Cifar10CNN` on CIFAR-10. The best model "
        "checkpoint is selected using **validation loss** (with exact ties broken by "
        "higher validation accuracy)."
    )

    if "is_training" not in st.session_state:
        st.session_state["is_training"] = False

    with st.form("training_config_form"):
        col1, col2, col3 = st.columns(3)
        epochs = col1.number_input("Epochs", min_value=1, max_value=100, value=config.epochs, step=1)
        batch_size = col2.selectbox("Batch Size", options=[32, 64, 128, 256], index=2)
        learning_rate = col3.number_input(
            "Learning Rate (Adam)",
            min_value=0.00001,
            max_value=0.1,
            value=config.learning_rate,
            step=0.0005,
            format="%.5f",
        )
        start_clicked = st.form_submit_button(
            "Start Training",
            disabled=st.session_state["is_training"],
            type="primary",
        )

    if start_clicked and not st.session_state["is_training"]:
        st.session_state["is_training"] = True
        try:
            run_config = ProjectConfig(
                epochs=int(epochs),
                batch_size=int(batch_size),
                learning_rate=float(learning_rate),
                seed=config.seed,
                val_fraction=config.val_fraction,
                dropout=config.dropout,
                data_dir=config.data_dir,
                models_dir=config.models_dir,
                device=str(resolve_device(config.device)),
            )

            progress_bar = st.progress(0, text="Preparing datasets and model...")
            status_text = st.empty()
            live_metrics = st.empty()
            chart_placeholder = st.empty()

            live_history: dict[str, list[float]] = {
                "epoch": [],
                "train_loss": [],
                "train_acc": [],
                "val_loss": [],
                "val_acc": [],
            }

            def _on_epoch_end(ep: int, total_ep: int, metrics: dict[str, float]) -> None:
                live_history["epoch"].append(float(ep))
                live_history["train_loss"].append(metrics["train_loss"])
                live_history["train_acc"].append(metrics["train_acc"])
                live_history["val_loss"].append(metrics["val_loss"])
                live_history["val_acc"].append(metrics["val_acc"])

                progress_bar.progress(ep / total_ep, text=f"Training Epoch {ep}/{total_ep}")
                status_text.info(
                    f"Epoch {ep}/{total_ep} | Train Loss: {metrics['train_loss']:.4f} | "
                    f"Val Loss: {metrics['val_loss']:.4f} | Train Acc: {metrics['train_acc']:.2%} | "
                    f"Val Acc: {metrics['val_acc']:.2%}"
                )
                with live_metrics.container():
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Epoch", f"{ep}/{total_ep}")
                    m2.metric("Train Loss", f"{metrics['train_loss']:.4f}")
                    m3.metric("Val Loss", f"{metrics['val_loss']:.4f}")
                    m4.metric("Val Accuracy", f"{metrics['val_acc']:.2%}")

                with chart_placeholder.container():
                    c_left, c_right = st.columns(2)
                    with c_left:
                        _render_fig(plot_loss_curves(live_history))
                    with c_right:
                        _render_fig(plot_accuracy_curves(live_history))

            result = train_model(run_config, progress_callback=_on_epoch_end)
            st.success(
                f"Training completed in {result.total_time_sec:.1f}s on `{result.device_used}`. "
                f"Best checkpoint saved at Epoch {result.best_epoch} "
                f"(Val Loss: {result.best_val_loss:.4f}, Val Acc: {result.best_val_acc:.2%})."
            )
            get_cached_model.clear()
        except Exception as exc:
            st.error(f"Training failed: {exc}")
        finally:
            st.session_state["is_training"] = False

    st.divider()
    st.subheader("Saved Training History")
    saved_history = load_training_history(config.history_path)
    if saved_history and "history" in saved_history:
        hist = saved_history["history"]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Best Epoch", f"{saved_history.get('best_epoch', 'N/A')}")
        s2.metric("Best Val Loss", f"{saved_history.get('best_val_loss', 0.0):.4f}")
        s3.metric("Best Val Accuracy", f"{saved_history.get('best_val_acc', 0.0):.2%}")
        s4.metric("Training Device", str(saved_history.get("device_used", "N/A")))

        c1, c2 = st.columns(2)
        with c1:
            _render_fig(plot_loss_curves(hist))
        with c2:
            _render_fig(plot_accuracy_curves(hist))
    else:
        st.info("No saved training history found. Start a training run above to generate curves.")


def render_model_evaluation(config: ProjectConfig) -> None:
    """Section 5: Held-out test evaluation metrics, confusion matrix, and error analysis."""
    st.title("Model Evaluation")
    st.markdown(
        "Evaluate the validation-selected best checkpoint on the **untouched official "
        "CIFAR-10 test set (10,000 images)**. Validation data is used strictly during "
        "training for model selection; test data is reserved for final assessment."
    )

    loaded = get_checkpoint_if_available(config)
    if loaded is None:
        st.warning(
            f"No saved checkpoint found at `{config.checkpoint_path}`. "
            "Train a model first in the **Training Dashboard**."
        )
        return

    model, _ = loaded
    if st.button("Run Evaluation on Official Test Set", type="primary"):
        with st.spinner("Evaluating best checkpoint on 10,000 held-out test images..."):
            try:
                _, _, test_loader, _ = create_data_loaders(config, download=True)
                eval_results = evaluate_model(
                    model,
                    test_loader,
                    device=resolve_device(config.device),
                    max_examples=8,
                )
                save_evaluation_results(eval_results, config.evaluation_path)
                st.session_state["latest_eval_with_examples"] = eval_results
                st.success("Test set evaluation completed and saved.")
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")
                return

    eval_data = st.session_state.get("latest_eval_with_examples") or load_evaluation_results(
        config.evaluation_path
    )
    if eval_data is None:
        st.info("Click **Run Evaluation on Official Test Set** to compute test metrics and charts.")
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Test Loss", f"{eval_data['test_loss']:.4f}")
    m2.metric("Test Accuracy", f"{eval_data['test_accuracy']:.2%}")
    m3.metric("Macro Precision", f"{eval_data['precision_macro']:.2%}")
    m4.metric("Macro Recall", f"{eval_data['recall_macro']:.2%}")
    m5.metric("Macro F1-Score", f"{eval_data['f1_macro']:.2%}")

    tab_cm, tab_cls, tab_conf, tab_ex = st.tabs(
        ["Confusion Matrix", "Per-Class Metrics", "Confidence Analysis", "Prediction Examples"]
    )

    with tab_cm:
        _render_fig(plot_confusion_matrix(eval_data["confusion_matrix"]))

    with tab_cls:
        _render_fig(plot_per_class_metrics(eval_data["per_class"]))
        per_class_df = pd.DataFrame(eval_data["per_class"])
        st.dataframe(per_class_df, use_container_width=True, hide_index=True)

    with tab_conf:
        if "confidences" in eval_data and "is_correct" in eval_data:
            _render_fig(
                plot_confidence_distribution(eval_data["confidences"], eval_data["is_correct"])
            )
        else:
            st.info("Re-run evaluation to view the prediction confidence distribution.")

    with tab_ex:
        if "correct_examples" in eval_data and "incorrect_examples" in eval_data:
            if eval_data["correct_examples"]:
                _render_fig(
                    plot_prediction_examples(
                        eval_data["correct_examples"],
                        cols=4,
                        title="Correctly Classified Test Examples",
                    )
                )
            if eval_data["incorrect_examples"]:
                _render_fig(
                    plot_prediction_examples(
                        eval_data["incorrect_examples"],
                        cols=4,
                        title="Incorrectly Classified Test Examples",
                    )
                )
        else:
            st.info(
                "Click **Run Evaluation on Official Test Set** above to display sample "
                "correct and incorrect test images."
            )


def render_image_prediction(config: ProjectConfig) -> None:
    """Section 6: Interactive image upload and single-image CNN inference."""
    st.title("Image Prediction")
    st.warning(LIMITATION_NOTICE)

    loaded = get_checkpoint_if_available(config)
    if loaded is None:
        st.error(
            f"Model checkpoint not found at `{config.checkpoint_path}`. "
            "Train the model first in the **Training Dashboard** before running predictions."
        )
        return

    model, payload = loaded
    uploaded_file = st.file_uploader(
        "Upload an image for classification (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file is None:
        st.info("Upload a PNG or JPEG image to view predicted class probabilities.")
        return

    if uploaded_file.size == 0:
        st.error("The uploaded file is empty (0 bytes). Please upload a valid image.")
        return

    try:
        image = Image.open(uploaded_file)
        image.load()
    except (UnidentifiedImageError, OSError, Exception) as exc:
        st.error(f"Could not decode the uploaded image: {exc}")
        return

    try:
        model_cfg = payload.get("model_config", {})
        norm_cfg = payload.get("normalization", {})
        result = predict_image(
            image=image,
            model=model,
            device=resolve_device(config.device),
            class_names=payload.get("class_names", list(CIFAR10_CLASSES)),
            image_size=int(model_cfg.get("image_size", config.image_size)),
            mean=norm_cfg.get("mean", CIFAR10_MEAN),
            std=norm_cfg.get("std", CIFAR10_STD),
            top_k=3,
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    col_img, col_res = st.columns([1.0, 1.4])
    with col_img:
        st.image(image.convert("RGB"), caption="Uploaded Image", use_container_width=True)
        st.metric("Predicted Class", result.predicted_class)
        st.metric("Confidence (Softmax)", f"{result.confidence:.2%}")
        st.caption("Confidence reflects relative model certainty across the 10 classes, not a guarantee of correctness.")

        st.subheader("Top-3 Predictions")
        for rank, (cls_name, prob) in enumerate(result.top_predictions, start=1):
            st.write(f"{rank}. **{cls_name}** — `{prob:.2%}`")

    with col_res:
        _render_fig(plot_prediction_probabilities(result.probabilities))
        prob_df = pd.DataFrame(
            [
                {"Class": cls_name, "Probability": f"{prob:.4f}", "Percentage": f"{prob:.2%}"}
                for cls_name, prob in sorted(
                    result.probabilities.items(), key=lambda x: x[1], reverse=True
                )
            ]
        )
        st.dataframe(prob_df, use_container_width=True, hide_index=True)


def render_model_information(config: ProjectConfig) -> None:
    """Section 7: Saved checkpoint metadata, limitations, and future improvements."""
    st.title("Model Information")

    loaded = get_checkpoint_if_available(config)
    if loaded is None:
        st.info(
            "No saved checkpoint is currently available. Train the model to inspect "
            "persisted checkpoint metadata."
        )
    else:
        model, payload = loaded
        total_params, trainable_params = count_parameters(model)
        best_metrics = payload.get("best_val_metrics", {})
        train_cfg = payload.get("training_config", {})
        extra_meta = payload.get("metadata", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Checkpoint Epoch", f"{payload.get('epoch', 'N/A')}")
        c2.metric("Trainable Parameters", f"{trainable_params:,}")
        c3.metric("Best Val Loss", f"{best_metrics.get('val_loss', 0.0):.4f}")
        c4.metric("Best Val Accuracy", f"{best_metrics.get('val_acc', 0.0):.2%}")

        st.subheader("Recorded Training & Checkpoint Metadata")
        meta_col1, meta_col2 = st.columns(2)
        with meta_col1:
            st.json(
                {
                    "checkpoint_path": str(config.checkpoint_path),
                    "total_parameters": total_params,
                    "trainable_parameters": trainable_params,
                    "device_used": extra_meta.get("device_used", train_cfg.get("device", "unknown")),
                    "model_config": payload.get("model_config", {}),
                    "normalization": payload.get("normalization", {}),
                }
            )
        with meta_col2:
            st.json({"training_config": train_cfg, "best_val_metrics": best_metrics})

    st.subheader("Known Limitations")
    st.markdown(
        """
        - **Domain & Resolution**: Trained exclusively on 32 × 32 CIFAR-10 images across 10 fixed categories; out-of-distribution photographs or other object classes cannot be recognized accurately.
        - **Model Capacity**: A compact 3-block CNN prioritizes fast training and CPU/laptop compatibility over state-of-the-art ImageNet-scale accuracy.
        - **Confidence Calibration**: Softmax probabilities can be overconfident on unfamiliar inputs.
        """
    )

    st.subheader("Potential Improvements")
    st.markdown(
        """
        - Add Batch Normalization (`nn.BatchNorm2d`) after convolutional layers for faster convergence and higher accuracy.
        - Experiment with residual connections, Cutout/RandAugment, or cosine learning-rate scheduling.
        - Apply temperature scaling on the validation set to calibrate output probabilities.
        """
    )


def main() -> None:
    """Configure Streamlit page and route between the seven application sections."""
    st.set_page_config(
        page_title="Image Classification with CNNs",
        page_icon="🖼️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    config = ProjectConfig()

    with st.sidebar:
        st.header("Navigation")
        selected_section = st.radio("Go to", SECTIONS, label_visibility="collapsed")
        st.divider()
        st.caption("System Status")
        ckpt_exists = config.checkpoint_path.exists()
        st.markdown(f"- **Device**: `{resolve_device(config.device)}`")
        st.markdown(f"- **Checkpoint**: {'Ready' if ckpt_exists else 'Not trained'}")
        st.markdown(f"- **Eval Results**: {'Available' if config.evaluation_path.exists() else 'Pending'}")

    handlers = {
        "Overview": render_overview,
        "Dataset Explorer": render_dataset_explorer,
        "CNN Architecture": render_architecture,
        "Training Dashboard": render_training_dashboard,
        "Model Evaluation": render_model_evaluation,
        "Image Prediction": render_image_prediction,
        "Model Information": render_model_information,
    }
    handlers[selected_section](config)


if __name__ == "__main__":
    main()
