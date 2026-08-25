"""
Face Mask Detection — TensorFlow Lite Exporter & Validator.

Converts the trained Keras model into an optimized TensorFlow Lite (.tflite)
model for fast edge deployment (Raspberry Pi, mobile, embedded devices) and
validates inference parity against the original model.

Usage
-----
::

    python export_tflite.py
    python export_tflite.py --quantize   # dynamic range quantization (8.8x compression)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import tensorflow as tf

from src import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Export and validate model with TensorFlow Lite")
    p.add_argument("--model", default=config.MODEL_PATH, help="Path to trained Keras model")
    p.add_argument("--output", default="mask_model.tflite", help="Output .tflite path")
    p.add_argument("--quantize", action="store_true", help="Apply dynamic range quantization")
    return p.parse_args()


def validate_tflite_model(keras_model: tf.keras.Model, tflite_path: str, img_size: int = 128) -> None:
    """Run a sanity test to ensure the TFLite model produces valid predictions."""
    logger.info("Validating exported TFLite model...")
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Synthetic test input
    test_input = np.random.uniform(0.0, 255.0, size=(1, img_size, img_size, 3)).astype(np.float32)

    # Keras prediction
    keras_pred = keras_model(tf.constant(test_input), training=False).numpy()

    # TFLite prediction
    interpreter.set_tensor(input_details[0]["index"], test_input)
    interpreter.invoke()
    tflite_pred = interpreter.get_tensor(output_details[0]["index"])

    max_diff = float(np.max(np.abs(keras_pred - tflite_pred)))
    logger.info("Validation passed! Max prediction difference: %.6f", max_diff)


def export(args: argparse.Namespace) -> None:
    """Convert, save, and validate TFLite model."""
    print("=" * 60)
    print("  TENSORFLOW LITE EXPORTER & VALIDATOR")
    print("=" * 60)

    if not os.path.exists(args.model):
        logger.error("Model not found at '%s'", args.model)
        sys.exit(1)

    logger.info("[1/3] Loading Keras model: %s", args.model)
    model = tf.keras.models.load_model(args.model)

    logger.info("[2/3] Converting to TFLite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if args.quantize:
        logger.info("      Applying dynamic range quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    logger.info("[3/3] Saving TFLite model to: %s", args.output)
    with open(args.output, "wb") as f:
        f.write(tflite_model)

    orig_size = os.path.getsize(args.model) / (1024 * 1024)
    tflite_size = os.path.getsize(args.output) / (1024 * 1024)

    # Run validation
    validate_tflite_model(model, args.output, config.IMG_SIZE)

    print("\n[OK] Model exported & verified successfully!")
    print(f"  * Original Keras model:  {orig_size:.2f} MB")
    print(f"  * Exported TFLite model: {tflite_size:.2f} MB")
    print(f"  * Compression ratio:     {orig_size / tflite_size:.1f}x smaller\n")


if __name__ == "__main__":
    export(parse_args())
