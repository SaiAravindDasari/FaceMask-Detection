"""
Shared pytest fixtures for the Face Mask Detection test suite.

All fixtures generate synthetic images with numpy so that tests
do **not** depend on the Kaggle dataset being present on disk.
"""

from __future__ import annotations

import numpy as np
import pytest

from app import app as flask_app


@pytest.fixture()
def client():
    """Flask test client — runs in-memory, no network needed."""
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


@pytest.fixture()
def sample_face_image() -> bytes:
    """Return JPEG bytes of a synthetic 200×200 colour image (skin-tone-ish).

    This is *not* guaranteed to trigger a face detection — it simply
    provides a valid decodable JPEG payload for API contract tests.
    """
    import cv2

    img = np.full((200, 200, 3), fill_value=180, dtype=np.uint8)
    # Add a rough oval to vaguely resemble a face
    cv2.ellipse(img, (100, 100), (60, 80), 0, 0, 360, (160, 140, 120), -1)
    _, encoded = cv2.imencode(".jpg", img)
    return encoded.tobytes()


@pytest.fixture()
def blank_image() -> bytes:
    """Return JPEG bytes of a plain black 300×300 image (no face)."""
    import cv2

    img = np.zeros((300, 300, 3), dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", img)
    return encoded.tobytes()


@pytest.fixture()
def tiny_image() -> bytes:
    """Return JPEG bytes of a very small 10×10 image (edge case)."""
    import cv2

    img = np.random.randint(0, 255, (10, 10, 3), dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", img)
    return encoded.tobytes()
