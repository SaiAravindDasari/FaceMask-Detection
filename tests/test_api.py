"""
API integration tests using Flask's in-memory test client.

These tests exercise the HTTP layer (routes, status codes, JSON schemas)
without starting a real network server.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Health & UI
# ---------------------------------------------------------------------------
class TestHealthEndpoint:
    """GET /health."""

    def test_returns_200(self, client) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_returns_ok_status(self, client) -> None:
        data = json.loads(resp := client.get("/health").data)
        assert data["status"] == "ok"


class TestIndexEndpoint:
    """GET /."""

    def test_returns_200(self, client) -> None:
        resp = client.get("/")
        assert resp.status_code == 200

    def test_contains_title(self, client) -> None:
        resp = client.get("/")
        assert b"Face Mask Detection" in resp.data


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
class TestPredictEndpoint:
    """POST /predict."""

    def test_missing_image_returns_400(self, client) -> None:
        resp = client.post("/predict")
        assert resp.status_code == 400
        data = json.loads(resp.data)
        assert data["summary"]["status"] == "ERROR"

    def test_valid_image_returns_200(self, client, sample_face_image: bytes) -> None:
        resp = client.post(
            "/predict",
            data={"image": (io.BytesIO(sample_face_image), "test.jpg")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert "faces" in data
        assert "summary" in data

    def test_blank_image_returns_200(self, client, blank_image: bytes) -> None:
        resp = client.post(
            "/predict",
            data={"image": (io.BytesIO(blank_image), "blank.jpg")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["summary"]["status"] in ("NO_FACE", "MASK", "NO_MASK", "UNCERTAIN")

    def test_tiny_image_returns_200(self, client, tiny_image: bytes) -> None:
        resp = client.post(
            "/predict",
            data={"image": (io.BytesIO(tiny_image), "tiny.jpg")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200

    def test_corrupt_image_returns_400(self, client) -> None:
        corrupt = b"this is not an image"
        resp = client.post(
            "/predict",
            data={"image": (io.BytesIO(corrupt), "corrupt.jpg")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 400
        data = json.loads(resp.data)
        assert data["summary"]["status"] == "ERROR"

    def test_custom_threshold(self, client, sample_face_image: bytes) -> None:
        resp = client.post(
            "/predict",
            data={
                "image": (io.BytesIO(sample_face_image), "test.jpg"),
                "confidence_threshold": "0.9",
            },
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200

    def test_invalid_threshold_uses_default(self, client, sample_face_image: bytes) -> None:
        resp = client.post(
            "/predict",
            data={
                "image": (io.BytesIO(sample_face_image), "test.jpg"),
                "confidence_threshold": "not_a_number",
            },
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200

    def test_response_schema(self, client, sample_face_image: bytes) -> None:
        resp = client.post(
            "/predict",
            data={"image": (io.BytesIO(sample_face_image), "test.jpg")},
            content_type="multipart/form-data",
        )
        data = json.loads(resp.data)

        # Top-level keys
        assert isinstance(data["faces"], list)
        assert isinstance(data["summary"], dict)
        assert "status" in data["summary"]
        assert "detail" in data["summary"]

        # Face result schema (if any faces detected)
        for face in data["faces"]:
            assert "box" in face
            assert "status" in face
            assert "confidence" in face
            assert "detail" in face
            box = face["box"]
            for key in ("x", "y", "w", "h"):
                assert key in box
                assert 0.0 <= box[key] <= 1.0


# ---------------------------------------------------------------------------
# Sample Images API
# ---------------------------------------------------------------------------
class TestSampleImagesEndpoint:
    """GET /api/sample-images."""

    def test_returns_200(self, client) -> None:
        resp = client.get("/api/sample-images")
        assert resp.status_code == 200

    def test_returns_json_with_keys(self, client) -> None:
        data = json.loads(client.get("/api/sample-images").data)
        assert "with_mask" in data
        assert "without_mask" in data
        assert isinstance(data["with_mask"], list)
        assert isinstance(data["without_mask"], list)


# ---------------------------------------------------------------------------
# Info API
# ---------------------------------------------------------------------------
class TestApiInfoEndpoint:
    """GET /api/info."""

    def test_returns_200(self, client) -> None:
        resp = client.get("/api/info")
        assert resp.status_code == 200

    def test_returns_expected_metadata(self, client) -> None:
        data = json.loads(client.get("/api/info").data)
        assert "classes" in data
        assert "model_path" in data
        assert "img_size" in data
        assert "is_tflite" in data
        assert data["img_size"] == 128
        assert "MASK" in data["classes"]
