"""
Face Mask Detection — Model Training Pipeline

Trains a binary classifier (mask vs no-mask) using MobileNetV2 transfer
learning. The training proceeds in two phases:
  1. Feature extraction — base model frozen, only the custom head trains
  2. Fine-tuning — last N layers of MobileNetV2 are unfrozen with a lower LR

Usage
-----
  python train_model.py                          # full training
  python train_model.py --epochs 2 --quick       # smoke test (2 epochs, no fine-tuning)
  python train_model.py --dataset path/to/data   # custom dataset path

Output
------
  mask_model.h5          — trained Keras model (used by app.py)
  training_history.json  — accuracy/loss per epoch for later plotting
"""

import argparse
import json
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
IMG_SIZE = 128
BATCH_SIZE = 32
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LAYERS = 30          # unfreeze the last N layers of MobileNetV2
INITIAL_LR = 1e-3
FINE_TUNE_LR = 1e-5
MODEL_OUTPUT = "mask_model.h5"
HISTORY_OUTPUT = "training_history.json"


def parse_args():
    parser = argparse.ArgumentParser(description="Train a face-mask classifier")
    parser.add_argument(
        "--dataset",
        type=str,
        default=DATASET_DIR,
        help="Path to the dataset directory (must contain with_mask/ and without_mask/ sub-folders)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=IMG_SIZE,
        help="Image input size (square). Must match IMG_SIZE in app.py (default: 128)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Training batch size (default: 32)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=INITIAL_EPOCHS,
        help="Epochs for the initial (head-only) training phase (default: 10)",
    )
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=FINE_TUNE_EPOCHS,
        help="Extra epochs for the fine-tuning phase (default: 10)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick smoke test — skip fine-tuning phase entirely",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=MODEL_OUTPUT,
        help="Path to save the trained model (default: mask_model.h5)",
    )
    return parser.parse_args()


def validate_dataset(dataset_dir: str):
    """Check that the dataset directory looks right before training."""
    if not os.path.isdir(dataset_dir):
        print(f"ERROR: Dataset directory not found: {dataset_dir}")
        print("       See dataset/README.md for download instructions.")
        sys.exit(1)

    subdirs = [
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ]
    if len(subdirs) < 2:
        print(f"ERROR: Expected at least 2 class sub-folders in {dataset_dir}")
        print(f"       Found: {subdirs}")
        print("       Expected: with_mask/ and without_mask/")
        sys.exit(1)

    for sub in subdirs:
        count = len(os.listdir(os.path.join(dataset_dir, sub)))
        print(f"  Found class '{sub}' with {count} images")


def augment(image, label):
    """Apply data augmentations using tf.image in the dataset pipeline."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    return image, label


def build_datasets(dataset_dir: str, img_size: int, batch_size: int):
    """Load images from directory, split 80/20 train/validation."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="binary",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="binary",
    )

    class_names = train_ds.class_names
    print(f"\n  Class mapping: {class_names}")
    print(f"  (Index 0 = '{class_names[0]}', Index 1 = '{class_names[1]}')")

    # Performance: map augmentation and prefetch
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = (
        train_ds.map(augment, num_parallel_calls=AUTOTUNE)
        .shuffle(1000)
        .prefetch(buffer_size=AUTOTUNE)
    )
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names


def build_model(img_size: int):
    """
    Build a MobileNetV2-based binary classifier.

    Architecture:
      Input → Rescaling [-1, 1] → MobileNetV2 (frozen)
      → GlobalAveragePooling2D → Dropout → Dense(128) → Dropout → Dense(1, sigmoid)
    """
    input_shape = (img_size, img_size, 3)

    # Pre-trained base
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze for phase 1

    # Build functional model
    inputs = layers.Input(shape=input_shape)
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs, name="mask_classifier")
    return model, base_model


def train(args):
    print("=" * 60)
    print("  FACE MASK DETECTION — MODEL TRAINING")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Validate and load dataset
    # ------------------------------------------------------------------
    print(f"\n[1/4] Loading dataset from: {args.dataset}")
    validate_dataset(args.dataset)
    train_ds, val_ds, class_names = build_datasets(
        args.dataset, args.img_size, args.batch_size
    )

    # ------------------------------------------------------------------
    # 2. Build model
    # ------------------------------------------------------------------
    print("\n[2/4] Building model (MobileNetV2 + custom head)")
    model, base_model = build_model(args.img_size)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=INITIAL_LR),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        ModelCheckpoint(
            args.output,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # ------------------------------------------------------------------
    # 3. Phase 1 — Train head only (base frozen)
    # ------------------------------------------------------------------
    print(f"\n[3/4] Phase 1: Training head ({args.epochs} epochs, base frozen)")
    history_phase1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # ------------------------------------------------------------------
    # 4. Phase 2 — Fine-tune top layers of base
    # ------------------------------------------------------------------
    if not args.quick:
        print(f"\n[4/4] Phase 2: Fine-tuning last {FINE_TUNE_LAYERS} layers "
              f"({args.fine_tune_epochs} epochs)")

        # Unfreeze the last FINE_TUNE_LAYERS layers of MobileNetV2
        base_model.trainable = True
        for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
            layer.trainable = False

        # Recompile with a much lower learning rate
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        total_epochs = args.epochs + args.fine_tune_epochs
        history_phase2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=total_epochs,
            initial_epoch=len(history_phase1.history["loss"]),
            callbacks=callbacks,
        )

        # Merge histories
        full_history = {}
        for key in history_phase1.history:
            full_history[key] = (
                history_phase1.history[key] + history_phase2.history[key]
            )
    else:
        print("\n[4/4] Skipping fine-tuning (--quick mode)")
        full_history = history_phase1.history

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    model.save(args.output)
    print(f"\n[OK] Model saved to: {args.output}")
    if not args.output.endswith(".keras"):
        keras_path = os.path.splitext(args.output)[0] + ".keras"
        model.save(keras_path)
        print(f"[OK] Native Keras format saved to: {keras_path}")

    # Convert numpy floats to plain floats for JSON serialisation
    serialisable_history = {
        k: [float(v) for v in vals]
        for k, vals in full_history.items()
    }
    with open(HISTORY_OUTPUT, "w") as f:
        json.dump(serialisable_history, f, indent=2)
    print(f"[OK] Training history saved to: {HISTORY_OUTPUT}")

    # Final metrics
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"\n  Final validation accuracy: {val_acc:.4f}")
    print(f"  Final validation loss:     {val_loss:.4f}")
    print(f"\n  Class mapping used: {class_names}")
    print("  (Update CLASS_LABELS in app.py if this doesn't match "
          "[\"MASK\", \"NO_MASK\"])")


if __name__ == "__main__":
    train(parse_args())
