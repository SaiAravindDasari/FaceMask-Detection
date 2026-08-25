"""
Face Mask Detection — Centralized Configuration.

All tuneable parameters are set here and can be overridden via environment
variables prefixed with ``FMD_``. Downstream modules import values from
this single source of truth.
"""

from __future__ import annotations

import os
from typing import Final

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_PATH: Final[str] = os.environ.get("FMD_MODEL_PATH", "mask_model.h5")
IMG_SIZE: Final[int] = int(os.environ.get("FMD_IMG_SIZE", "128"))

# Binary and 3-Class Label Sets
CLASS_LABELS: Final[list[str]] = ["MASK", "NO_MASK"]
CLASS_LABELS_3: Final[list[str]] = ["MASK", "NO_MASK", "INCORRECT_MASK"]

DEFAULT_CONFIDENCE_THRESHOLD: Final[float] = float(
    os.environ.get("FMD_CONFIDENCE_THRESHOLD", "0.65")
)

# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
SERVER_HOST: Final[str] = os.environ.get("FMD_HOST", "0.0.0.0")
SERVER_PORT: Final[int] = int(os.environ.get("FMD_PORT", "5000"))
MAX_CONTENT_LENGTH: Final[int] = (
    int(os.environ.get("FMD_MAX_UPLOAD_MB", "16")) * 1024 * 1024
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: Final[str] = os.environ.get("FMD_LOG_LEVEL", "INFO")

# ---------------------------------------------------------------------------
# Face Detection (Haar Cascade)
# ---------------------------------------------------------------------------
HAAR_CASCADE_PATH: Final[str | None] = os.environ.get("FMD_CASCADE_PATH")
MIN_FACE_SIZE: Final[tuple[int, int]] = (30, 30)
SCALE_FACTOR: Final[float] = 1.1
MIN_NEIGHBORS: Final[int] = 4

# ---------------------------------------------------------------------------
# Colours (BGR for OpenCV drawing)
# ---------------------------------------------------------------------------
COLORS: Final[dict[str, tuple[int, int, int]]] = {
    "MASK": (0, 180, 0),             # green
    "NO_MASK": (0, 0, 220),          # red
    "INCORRECT_MASK": (0, 140, 255), # orange / amber
    "UNCERTAIN": (200, 140, 0),      # yellow-amber
}

DETAIL_MAP: Final[dict[str, str]] = {
    "MASK": "Mask covers nose and mouth.",
    "NO_MASK": "No mask detected.",
    "INCORRECT_MASK": "Improper mask detected (nose/mouth uncovered).",
    "UNCERTAIN": "Mask coverage unclear.",
}

# ---------------------------------------------------------------------------
# RTSP & CCTV Stream Configuration
# ---------------------------------------------------------------------------
RTSP_RECONNECT_DELAY_SEC: Final[float] = float(os.environ.get("FMD_RTSP_RECONNECT_SEC", "3.0"))
RTSP_FRAME_BUFFER_SIZE: Final[int] = int(os.environ.get("FMD_RTSP_BUFFER_SIZE", "5"))
