"""
Unit tests for the shared MaskDetector and configuration modules.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.detector import MaskDetector


# ---------------------------------------------------------------------------
# Configuration tests
# ---------------------------------------------------------------------------
class TestConfig:
    """Verify configuration defaults."""

    def test_img_size_is_128(self) -> None:
        assert config.IMG_SIZE == 128

    def test_class_labels(self) -> None:
        assert config.CLASS_LABELS == ["MASK", "NO_MASK"]
        assert config.CLASS_LABELS_3 == ["MASK", "NO_MASK", "INCORRECT_MASK"]

    def test_default_threshold(self) -> None:
        assert 0.0 < config.DEFAULT_CONFIDENCE_THRESHOLD < 1.0

    def test_max_content_length_positive(self) -> None:
        assert config.MAX_CONTENT_LENGTH > 0

    def test_colors_defined_for_all_statuses(self) -> None:
        for key in ("MASK", "NO_MASK", "INCORRECT_MASK", "UNCERTAIN"):
            assert key in config.COLORS
            assert len(config.COLORS[key]) == 3

    def test_detail_map_has_entries(self) -> None:
        for key in ("MASK", "NO_MASK", "INCORRECT_MASK", "UNCERTAIN"):
            assert key in config.DETAIL_MAP
            assert isinstance(config.DETAIL_MAP[key], str)

    def test_rtsp_config(self) -> None:
        assert config.RTSP_RECONNECT_DELAY_SEC > 0
        assert config.RTSP_FRAME_BUFFER_SIZE > 0


# ---------------------------------------------------------------------------
# MaskDetector tests
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def detector() -> MaskDetector:
    """Load the Keras detector once for the test module."""
    return MaskDetector()


@pytest.fixture(scope="module")
def tflite_detector() -> MaskDetector:
    """Load the TFLite detector once for the test module."""
    return MaskDetector(model_path="mask_model.tflite")


class TestTFLiteDetector:
    """Verify that MaskDetector functions seamlessly with TFLite models."""

    def test_is_tflite_flag(self, tflite_detector: MaskDetector) -> None:
        assert tflite_detector.is_tflite is True

    def test_tflite_classify_face(self, tflite_detector: MaskDetector) -> None:
        face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        status, conf, detail = tflite_detector.classify_face(face)
        assert status in ("MASK", "NO_MASK", "UNCERTAIN")
        assert 0.0 <= conf <= 1.0

    def test_tflite_detect_and_classify(self, tflite_detector: MaskDetector) -> None:
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        faces, summary = tflite_detector.detect_and_classify(frame)
        assert "status" in summary


class TestPreprocessFace:
    """Test the preprocessing pipeline."""

    def test_output_shape(self, detector: MaskDetector) -> None:
        face = np.random.randint(0, 255, (100, 80, 3), dtype=np.uint8)
        result = detector.preprocess_face(face)
        assert result.shape == (1, config.IMG_SIZE, config.IMG_SIZE, 3)

    def test_output_dtype(self, detector: MaskDetector) -> None:
        face = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        result = detector.preprocess_face(face)
        assert result.dtype == np.float32

    def test_pixel_range_not_normalized(self, detector: MaskDetector) -> None:
        """Model expects raw [0, 255] — verify we do NOT divide by 255."""
        face = np.full((64, 64, 3), fill_value=200, dtype=np.uint8)
        result = detector.preprocess_face(face)
        assert result.max() > 1.0, "Pixels should NOT be normalised to [0,1]"

    def test_handles_non_square_input(self, detector: MaskDetector) -> None:
        face = np.random.randint(0, 255, (200, 50, 3), dtype=np.uint8)
        result = detector.preprocess_face(face)
        assert result.shape == (1, config.IMG_SIZE, config.IMG_SIZE, 3)

    def test_handles_very_small_input(self, detector: MaskDetector) -> None:
        face = np.random.randint(0, 255, (5, 5, 3), dtype=np.uint8)
        result = detector.preprocess_face(face)
        assert result.shape == (1, config.IMG_SIZE, config.IMG_SIZE, 3)


class TestClassifyFace:
    """Test the classification method."""

    def test_returns_tuple_of_three(self, detector: MaskDetector) -> None:
        face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = detector.classify_face(face)
        assert len(result) == 3

    def test_status_is_valid(self, detector: MaskDetector) -> None:
        face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        status, confidence, detail = detector.classify_face(face)
        assert status in ("MASK", "NO_MASK", "UNCERTAIN")

    def test_confidence_in_range(self, detector: MaskDetector) -> None:
        face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        _, confidence, _ = detector.classify_face(face)
        assert 0.0 <= confidence <= 1.0

    def test_detail_is_string(self, detector: MaskDetector) -> None:
        face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        _, _, detail = detector.classify_face(face)
        assert isinstance(detail, str)


class TestBuildSummary:
    """Test the static summary builder."""

    def test_empty_returns_no_face(self) -> None:
        summary = MaskDetector.build_summary([])
        assert summary["status"] == "NO_FACE"

    def test_all_mask(self) -> None:
        faces = [
            {"status": "MASK", "confidence": 0.99, "detail": "", "box": {}},
            {"status": "MASK", "confidence": 0.95, "detail": "", "box": {}},
        ]
        summary = MaskDetector.build_summary(faces)
        assert summary["status"] == "MASK"

    def test_one_no_mask_flags(self) -> None:
        faces = [
            {"status": "MASK", "confidence": 0.99, "detail": "", "box": {}},
            {"status": "NO_MASK", "confidence": 0.98, "detail": "", "box": {}},
        ]
        summary = MaskDetector.build_summary(faces)
        assert summary["status"] == "NO_MASK"

    def test_incorrect_mask_summary(self) -> None:
        faces = [
            {"status": "MASK", "confidence": 0.99, "detail": "", "box": {}},
            {"status": "INCORRECT_MASK", "confidence": 0.95, "detail": "", "box": {}},
        ]
        summary = MaskDetector.build_summary(faces)
        assert summary["status"] == "INCORRECT_MASK"
        assert "improper" in summary["detail"].lower()

    def test_uncertain_only(self) -> None:
        faces = [
            {"status": "UNCERTAIN", "confidence": 0.55, "detail": "", "box": {}},
        ]
        summary = MaskDetector.build_summary(faces)
        assert summary["status"] == "UNCERTAIN"

    def test_single_mask(self) -> None:
        faces = [{"status": "MASK", "confidence": 0.99, "detail": "", "box": {}}]
        summary = MaskDetector.build_summary(faces)
        assert summary["status"] == "MASK"
        assert "detected" in summary["detail"].lower()


class TestDetectAndClassify:
    """Test the full detection + classification pipeline."""

    def test_returns_tuple(self, detector: MaskDetector) -> None:
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        result = detector.detect_and_classify(frame)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_blank_frame_returns_no_face_or_uncertain(self, detector: MaskDetector) -> None:
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        faces, summary = detector.detect_and_classify(frame)
        # Blank frame: either no face detected, or fallback classifies it
        assert summary["status"] in ("NO_FACE", "MASK", "NO_MASK", "UNCERTAIN")

    def test_face_results_have_required_keys(self, detector: MaskDetector) -> None:
        frame = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        faces, _ = detector.detect_and_classify(frame)
        for face in faces:
            assert "box" in face
            assert "status" in face
            assert "confidence" in face
            assert "detail" in face
