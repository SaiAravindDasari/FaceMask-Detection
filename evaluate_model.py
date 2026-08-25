"""
Face Mask Detection — Model Evaluation & Diagnostic Suite.

Loads the trained model and generates comprehensive evaluation metrics and visualizations:
  • Confusion matrix heatmap
  • Classification report (precision / recall / F1 / support)
  • Receiver Operating Characteristic (ROC) curve & AUC
  • Precision-Recall (PR) curve & Average Precision
  • Training history curves (accuracy & loss over epochs)
  • Stratified sample predictions grid with confidence scores

Usage
-----
::

    python evaluate_model.py
    python evaluate_model.py --fail-under 0.95
    python evaluate_model.py --model mask_model.h5 --dataset dataset/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless backend for servers / CI
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
import tensorflow as tf

from src import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Display labels for readable figures
DISPLAY_LABELS = ["Mask", "No Mask"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Evaluate the trained mask classifier")
    p.add_argument("--model", default=config.MODEL_PATH, help="Path to trained model")
    p.add_argument(
        "--dataset",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset"),
        help="Dataset directory",
    )
    p.add_argument("--history", default="training_history.json", help="Training history JSON")
    p.add_argument("--output-dir", default="results", help="Where to save results")
    p.add_argument("--batch-size", type=int, default=32, help="Validation batch size")
    p.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="Minimum overall accuracy threshold for CI gating (e.g. 0.95)",
    )
    return p.parse_args()


def load_validation_set(dataset_dir: str, batch_size: int = 32) -> tf.data.Dataset:
    """Load the validation split deterministically."""
    return tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=batch_size,
        label_mode="binary",
        shuffle=True,
    )


def collect_predictions(
    model: tf.keras.Model,
    val_ds: tf.data.Dataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Run inference over the entire validation dataset."""
    y_true_list: list[int] = []
    y_prob_list: list[float] = []
    images_sample: list[np.ndarray] = []
    collected_enough = False

    for batch_images, batch_labels in val_ds:
        preds = model(batch_images, training=False).numpy()
        y_true_list.extend(batch_labels.numpy().flatten().astype(int).tolist())
        y_prob_list.extend(preds.flatten().tolist())

        if not collected_enough:
            for img in batch_images.numpy():
                images_sample.append(img)
                if len(images_sample) >= 16:
                    collected_enough = True
                    break

    y_true = np.array(y_true_list, dtype=int)
    y_prob = np.array(y_prob_list, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    return y_true, y_pred, y_prob, images_sample


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: str) -> None:
    """Plot and save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=DISPLAY_LABELS,
        yticklabels=DISPLAY_LABELS,
        linewidths=0.8,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    plt.xlabel("Predicted Label", fontsize=12, fontweight="bold")
    plt.ylabel("Ground Truth Label", fontsize=12, fontweight="bold")
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info("Confusion matrix saved to: %s", output_path)


def plot_roc_pr_curves(y_true: np.ndarray, y_prob: np.ndarray, output_dir: str) -> None:
    """Plot and save ROC and Precision-Recall diagnostic curves."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    # 1. ROC Curve
    plt.figure(figsize=(6.5, 5.5))
    plt.plot(fpr, tpr, color="#1F6FEB", lw=2.5, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#8A968F", linestyle="--", lw=1.5, label="Random Guess")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("Receiver Operating Characteristic (ROC)", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", frameon=True)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = os.path.join(output_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()
    logger.info("ROC curve saved to: %s", roc_path)

    # 2. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(6.5, 5.5))
    plt.plot(recall, precision, color="#0E8F5F", lw=2.5, label=f"PR Curve (AUC = {pr_auc:.4f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curve", fontsize=14, fontweight="bold")
    plt.legend(loc="lower left", frameon=True)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    pr_path = os.path.join(output_dir, "pr_curve.png")
    plt.savefig(pr_path, dpi=150)
    plt.close()
    logger.info("Precision-Recall curve saved to: %s", pr_path)


def plot_training_curves(history: dict[str, list[float]], output_path: str) -> None:
    """Plot accuracy and loss training history."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["accuracy"]) + 1)

    axes[0].plot(epochs, history["accuracy"], "o-", label="Train", color="#1F6FEB", lw=2)
    axes[0].plot(epochs, history["val_accuracy"], "s-", label="Validation", color="#0E8F5F", lw=2)
    axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0.8, 1.01])

    axes[1].plot(epochs, history["loss"], "o-", label="Train", color="#1F6FEB", lw=2)
    axes[1].plot(epochs, history["val_loss"], "s-", label="Validation", color="#C4351C", lw=2)
    axes[1].set_title("Model Loss", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info("Training curves saved to: %s", output_path)


def plot_sample_predictions(
    images: list[np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_path: str,
) -> None:
    """Render a 4x4 grid of sample predictions."""
    n = min(16, len(images))
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.2 * rows))
    axes = axes.flatten()

    for i in range(n):
        img = images[i].astype("uint8")
        true_label = DISPLAY_LABELS[y_true[i]]
        pred_label = DISPLAY_LABELS[y_pred[i]]
        conf = y_prob[i] if y_pred[i] == 1 else (1.0 - y_prob[i])
        correct = (y_true[i] == y_pred[i])

        axes[i].imshow(img)
        axes[i].set_title(
            f"True: {true_label} | Pred: {pred_label}\nConf: {conf:.1%}",
            fontsize=9.5,
            color="#0E8F5F" if correct else "#C4351C",
            fontweight="bold",
        )
        axes[i].axis("off")

    for i in range(n, len(axes)):
        axes[i].axis("off")

    plt.suptitle("Sample Predictions (Validation Subset)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Sample predictions saved to: %s", output_path)


def evaluate(args: argparse.Namespace) -> None:
    """Execute evaluation and metric exports."""
    print("=" * 60)
    print("  FACE MASK DETECTION — EVALUATION & DIAGNOSTICS")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.model):
        logger.error("Model not found at '%s'", args.model)
        sys.exit(1)

    logger.info("[1/4] Loading model: %s", args.model)
    model = tf.keras.models.load_model(args.model)

    logger.info("[2/4] Loading validation dataset: %s", args.dataset)
    val_ds = load_validation_set(args.dataset, args.batch_size)
    y_true, y_pred, y_prob, sample_images = collect_predictions(model, val_ds)

    logger.info("[3/4] Computing metrics across %d validation samples", len(y_true))
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=DISPLAY_LABELS, digits=4
    )

    print(f"\n  Validation Accuracy: {acc:.4%}\n")
    print(report)

    # Save classification report text
    report_path = os.path.join(args.output_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Face Mask Detection — Model Evaluation Report\n")
        f.write(f"Overall Accuracy: {acc:.4%}\n\n")
        f.write(report)
    logger.info("Classification report saved to: %s", report_path)

    logger.info("[4/4] Generating diagnostic visualizations")
    plot_confusion_matrix(y_true, y_pred, os.path.join(args.output_dir, "confusion_matrix.png"))
    plot_roc_pr_curves(y_true, y_prob, args.output_dir)
    plot_sample_predictions(
        sample_images, y_true[:16], y_pred[:16], y_prob[:16],
        os.path.join(args.output_dir, "sample_predictions.png"),
    )

    if os.path.exists(args.history):
        with open(args.history, "r", encoding="utf-8") as f:
            history = json.load(f)
        plot_training_curves(history, os.path.join(args.output_dir, "training_curves.png"))

    print(f"\n[OK] All evaluation artifacts saved in '{args.output_dir}/'")

    # CI quality gate
    if args.fail_under is not None:
        if acc < args.fail_under:
            logger.error(
                "Quality Gate Failed: Accuracy %.4f is below required threshold %.4f",
                acc, args.fail_under,
            )
            sys.exit(1)
        logger.info("Quality Gate Passed: Accuracy %.4f >= %.4f", acc, args.fail_under)


if __name__ == "__main__":
    evaluate(parse_args())
