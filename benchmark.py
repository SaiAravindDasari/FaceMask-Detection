"""
Face Mask Detection — Performance Benchmarking Suite.

Measures inference latency (P50, P90, P95, P99, Mean), throughput (FPS),
and disk footprint across Keras (.h5) and TensorFlow Lite (.tflite) models.

Usage
-----
::

    python benchmark.py
    python benchmark.py --iterations 200 --warmup 20
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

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
    p = argparse.ArgumentParser(description="Benchmark model latency and throughput")
    p.add_argument("--keras-model", default=config.MODEL_PATH, help="Path to Keras model")
    p.add_argument("--tflite-model", default="mask_model.tflite", help="Path to TFLite model")
    p.add_argument("--iterations", type=int, default=100, help="Number of benchmark iterations")
    p.add_argument("--warmup", type=int, default=15, help="Number of warmup iterations")
    return p.parse_args()


def benchmark_keras(model_path: str, iterations: int, warmup: int) -> dict[str, float] | None:
    """Benchmark Keras model inference latency."""
    if not os.path.exists(model_path):
        logger.warning("Keras model not found at '%s', skipping...", model_path)
        return None

    logger.info("Loading Keras model: %s", model_path)
    model = tf.keras.models.load_model(model_path)
    dummy_input = tf.constant(
        np.random.uniform(0.0, 255.0, size=(1, config.IMG_SIZE, config.IMG_SIZE, 3)).astype(np.float32)
    )

    # Warmup
    for _ in range(warmup):
        _ = model(dummy_input, training=False)

    latencies_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = model(dummy_input, training=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    return {
        "model": "Keras (MobileNetV2)",
        "size_mb": size_mb,
        "mean_ms": float(np.mean(latencies_ms)),
        "std_ms": float(np.std(latencies_ms)),
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p90_ms": float(np.percentile(latencies_ms, 90)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "fps": 1000.0 / float(np.mean(latencies_ms)),
    }


def benchmark_tflite(model_path: str, iterations: int, warmup: int) -> dict[str, float] | None:
    """Benchmark TensorFlow Lite model inference latency."""
    if not os.path.exists(model_path):
        logger.warning("TFLite model not found at '%s', skipping...", model_path)
        return None

    logger.info("Loading TFLite model: %s", model_path)
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    dummy_input = np.random.uniform(
        0.0, 255.0, size=(1, config.IMG_SIZE, config.IMG_SIZE, 3)
    ).astype(np.float32)

    # Warmup
    for _ in range(warmup):
        interpreter.set_tensor(input_index, dummy_input)
        interpreter.invoke()

    latencies_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        interpreter.set_tensor(input_index, dummy_input)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_index)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    return {
        "model": "TFLite (Quantized)",
        "size_mb": size_mb,
        "mean_ms": float(np.mean(latencies_ms)),
        "std_ms": float(np.std(latencies_ms)),
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p90_ms": float(np.percentile(latencies_ms, 90)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "fps": 1000.0 / float(np.mean(latencies_ms)),
    }


def main() -> None:
    args = parse_args()
    print("=" * 65)
    print("  FACE MASK DETECTION — INFERENCE BENCHMARK")
    print(f"  Iterations: {args.iterations} | Warmup: {args.warmup} | Input: {config.IMG_SIZE}x{config.IMG_SIZE}x3")
    print("=" * 65 + "\n")

    results = []
    res_k = benchmark_keras(args.keras_model, args.iterations, args.warmup)
    if res_k:
        results.append(res_k)

    res_t = benchmark_tflite(args.tflite_model, args.iterations, args.warmup)
    if res_t:
        results.append(res_t)

    if not results:
        print("No models available to benchmark.")
        return

    print("\n" + "=" * 65)
    print("  BENCHMARK RESULTS")
    print("=" * 65)
    print(
        f"{'Model Format':<22} | {'Size (MB)':<9} | {'P50 (ms)':<8} | {'P95 (ms)':<8} | {'Mean ± Std':<14} | {'FPS':<7}"
    )
    print("-" * 75)
    for r in results:
        ms_str = f"{r['mean_ms']:.1f} ± {r['std_ms']:.1f}"
        print(
            f"{r['model']:<22} | {r['size_mb']:>7.2f} MB | {r['p50_ms']:>6.1f} ms | {r['p95_ms']:>6.1f} ms | {ms_str:>14} | {r['fps']:>6.1f}"
        )
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
