"""
Face Mask Detection — ONNX Exporter.

Converts the trained Keras model to Open Neural Network Exchange (``.onnx``)
format for deployment across C++, C#, Java, Rust, and ONNX Runtime.

Prerequisites
-------------
::

    pip install tf2onnx onnx

Usage
-----
::

    python export_onnx.py
    python export_onnx.py --model mask_model.h5 --output mask_model.onnx
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Export model to ONNX")
    p.add_argument("--model", default="mask_model.h5", help="Path to trained Keras model")
    p.add_argument("--output", default="mask_model.onnx", help="Output .onnx path")
    p.add_argument("--opset", type=int, default=13, help="ONNX opset version")
    return p.parse_args()


def export(args: argparse.Namespace) -> None:
    """Convert and export Keras model to ONNX format."""
    print("=" * 60)
    print("  ONNX MODEL EXPORTER")
    print("=" * 60)

    if not os.path.exists(args.model):
        logger.error("Model not found at '%s'", args.model)
        sys.exit(1)

    try:
        import tf2onnx  # noqa: F401
        import onnx  # noqa: F401
    except ImportError:
        logger.error(
            "Required packages not installed. Run:\n"
            "  pip install tf2onnx onnx\n"
            "Then re-run this script."
        )
        sys.exit(1)

    import tensorflow as tf

    logger.info("[1/3] Loading Keras model from: %s", args.model)
    model = tf.keras.models.load_model(args.model)

    logger.info("[2/3] Converting to ONNX (Opset %d)…", args.opset)
    input_signature = [
        tf.TensorSpec(model.input_shape, tf.float32, name="input_image")
    ]
    model_proto, _ = tf2onnx.convert.from_keras(
        model,
        input_signature=input_signature,
        opset=args.opset,
        output_path=args.output,
    )

    # Validate the exported model
    onnx_model = onnx.load(args.output)
    onnx.checker.check_model(onnx_model)

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    logger.info("[3/3] ONNX model saved to: %s (%.2f MB)", args.output, size_mb)
    logger.info("Model validation passed (onnx.checker.check_model).")
    print("\n[OK] Export complete. Deploy with ONNX Runtime in Python, C++, C#, JS, Rust, Go.")


if __name__ == "__main__":
    export(parse_args())
