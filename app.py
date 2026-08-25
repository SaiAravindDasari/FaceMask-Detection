"""
Face Mask Detection — Flask Inference Server.

Serves a trained MobileNetV2 model behind a REST API.  The web dashboard
(``index.html``) and external clients send images to ``POST /predict`` and
receive per-face classification results with bounding boxes.

Endpoints
---------
``POST /predict``
    Accepts ``multipart/form-data`` with field ``image`` (JPEG/PNG).
    Returns JSON with ``faces`` array and ``summary``.

``GET /health``
    Liveness probe — returns ``{"status": "ok"}``.

``GET /``
    Serves the single-page web dashboard.

``GET /api/sample-images``
    Returns URLs for dataset sample images (for 1-click testing).

``GET /dataset/<path>``
    Static file server for dataset images.

Usage
-----
::

    python app.py                        # development server
    waitress-serve --port=5000 app:app   # production server
"""

from __future__ import annotations

import glob
import logging
import os
import time
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

from src import config
from src.detector import MaskDetector

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flask Application
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
CORS(app)

# ---------------------------------------------------------------------------
# Model (initialised once at import time)
# ---------------------------------------------------------------------------
detector = MaskDetector()


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def payload_too_large(error: Any) -> tuple[Response, int]:
    """Handle oversized uploads."""
    max_mb = config.MAX_CONTENT_LENGTH // (1024 * 1024)
    return jsonify({
        "faces": [],
        "summary": {
            "status": "ERROR",
            "detail": f"Upload exceeds {max_mb} MB limit.",
        },
    }), 413


@app.errorhandler(500)
def internal_error(error: Any) -> tuple[Response, int]:
    """Handle unexpected server errors."""
    logger.exception("Unhandled server error: %s", error)
    return jsonify({
        "faces": [],
        "summary": {"status": "ERROR", "detail": "Internal server error."},
    }), 500


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict() -> tuple[Response, int]:
    """Detect and classify face masks in an uploaded image."""
    start = time.monotonic()

    if "image" not in request.files:
        return jsonify({
            "faces": [],
            "summary": {"status": "ERROR", "detail": "No image field in request."},
        }), 400

    # Parse optional confidence threshold
    try:
        threshold = float(
            request.form.get("confidence_threshold", config.DEFAULT_CONFIDENCE_THRESHOLD)
        )
    except (ValueError, TypeError):
        threshold = config.DEFAULT_CONFIDENCE_THRESHOLD

    # Decode image
    file_bytes = np.frombuffer(request.files["image"].read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({
            "faces": [],
            "summary": {"status": "ERROR", "detail": "Could not decode image."},
        }), 400

    # Run inference via shared detector
    face_results, summary = detector.detect_and_classify(frame, threshold)

    elapsed_ms = (time.monotonic() - start) * 1000
    logger.info(
        "POST /predict — %d face(s), status=%s, %.0f ms",
        len(face_results),
        summary["status"],
        elapsed_ms,
    )

    return jsonify({"faces": face_results, "summary": summary}), 200


@app.route("/health", methods=["GET"])
def health() -> tuple[Response, int]:
    """Liveness / readiness probe."""
    return jsonify({"status": "ok"}), 200


@app.route("/", methods=["GET"])
def index() -> Response:
    """Serve the single-page web dashboard."""
    return send_from_directory(".", "index.html")


@app.route("/api/sample-images", methods=["GET"])
def sample_images() -> tuple[Response, int]:
    """Return a small set of dataset image URLs for 1-click testing."""
    mask_samples = [
        os.path.basename(p)
        for p in sorted(glob.glob(os.path.join("dataset", "with_mask", "*.jpg")))[:4]
    ]
    nomask_samples = [
        os.path.basename(p)
        for p in sorted(glob.glob(os.path.join("dataset", "without_mask", "*.jpg")))[:4]
    ]
    return jsonify({
        "with_mask": [f"/dataset/with_mask/{f}" for f in mask_samples],
        "without_mask": [f"/dataset/without_mask/{f}" for f in nomask_samples],
    }), 200


@app.route("/dataset/<path:filename>", methods=["GET"])
def serve_dataset(filename: str) -> Response:
    """Serve dataset images for sample testing."""
    return send_from_directory("dataset", filename)


@app.route("/api/info", methods=["GET"])
def api_info() -> tuple[Response, int]:
    """Return model runtime specifications and system information."""
    return jsonify({
        "model_path": detector.model_path,
        "is_tflite": detector.is_tflite,
        "img_size": detector.img_size,
        "classes": config.CLASS_LABELS,
        "default_threshold": config.DEFAULT_CONFIDENCE_THRESHOLD,
        "max_upload_mb": config.MAX_CONTENT_LENGTH // (1024 * 1024),
    }), 200


# ---------------------------------------------------------------------------
# Development Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info(
        "Starting development server on http://%s:%d",
        config.SERVER_HOST,
        config.SERVER_PORT,
    )
    app.run(
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        debug=False,
    )
