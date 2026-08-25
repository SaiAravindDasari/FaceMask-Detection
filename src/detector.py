"""
Face Mask Detection — Shared Inference Module.

Provides the :class:`MaskDetector` class that encapsulates model loading,
Haar Cascade face detection, and per-face mask classification.  Used by
``app.py``, ``detect_realtime.py``, and ``process_video.py`` so that the
preprocessing and inference logic is defined in exactly one place.

Thread-safety
-------------
``model.predict()`` is **not** thread-safe under multi-threaded WSGI
servers.  This module calls the model as a callable
(``self._model(tensor, training=False)``) which is safe for concurrent use
across threads once the graph has been built.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
import tensorflow as tf

from src import config

logger = logging.getLogger(__name__)


class MaskDetector:
    """Thread-safe face mask detector using MobileNetV2 + Haar Cascade.

    Parameters
    ----------
    model_path : str, optional
        Path to the trained Keras ``.h5`` or ``.keras`` model file.
        Defaults to :data:`src.config.MODEL_PATH`.
    img_size : int, optional
        Input image dimension (square).  Must match the training input size.
        Defaults to :data:`src.config.IMG_SIZE`.
    confidence_threshold : float, optional
        Minimum confidence to emit a definitive MASK / NO_MASK label.
        Below this value the result is ``UNCERTAIN``.
        Defaults to :data:`src.config.DEFAULT_CONFIDENCE_THRESHOLD`.
    """

    def __init__(
        self,
        model_path: str | None = None,
        img_size: int | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        self.model_path = model_path or config.MODEL_PATH
        self.img_size = img_size or config.IMG_SIZE
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else config.DEFAULT_CONFIDENCE_THRESHOLD
        )

        logger.info("Loading model from: %s", self.model_path)
        self.is_tflite = str(self.model_path).endswith(".tflite")
        if self.is_tflite:
            self._interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
            self._interpreter.allocate_tensors()
            self._input_details = self._interpreter.get_input_details()
            self._output_details = self._interpreter.get_output_details()
            self._model = None
            logger.info("TFLite Model loaded successfully.")
        else:
            self._model = tf.keras.models.load_model(self.model_path)
            self._interpreter = None
            logger.info(
                "Keras Model loaded — input shape: %s, params: %s",
                self._model.input_shape,
                f"{self._model.count_params():,}",
            )

        cascade_path = config.HAAR_CASCADE_PATH or (
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        if self._face_cascade.empty():
            raise RuntimeError(f"Failed to load Haar Cascade from: {cascade_path}")
        logger.info("Haar Cascade loaded from: %s", cascade_path)

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    def preprocess_face(self, face_bgr: np.ndarray) -> np.ndarray:
        """Resize and convert a BGR face crop to a model-ready float32 tensor.

        The trained model contains an internal ``Rescaling(1/127.5, -1)``
        layer that maps [0, 255] → [-1, 1].  **Do not** normalise here.

        Returns
        -------
        np.ndarray
            Shape ``(1, img_size, img_size, 3)``, dtype ``float32``.
        """
        face = cv2.resize(face_bgr, (self.img_size, self.img_size))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = face.astype("float32")
        return np.expand_dims(face, axis=0)

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------
    def classify_face(
        self,
        face_crop: np.ndarray,
        threshold: float | None = None,
    ) -> tuple[str, float, str]:
        """Classify a single face crop as MASK, NO_MASK, or UNCERTAIN.

        Parameters
        ----------
        face_crop : np.ndarray
            BGR image of a face region.
        threshold : float, optional
            Override the instance-level confidence threshold.

        Returns
        -------
        tuple[str, float, str]
            ``(status, confidence, detail)`` where *status* is one of
            ``MASK``, ``NO_MASK``, ``UNCERTAIN``.
        """
        threshold = threshold if threshold is not None else self.confidence_threshold
        tensor = self.preprocess_face(face_crop)

        # Inference via TFLite or Keras
        if self.is_tflite and self._interpreter is not None:
            self._interpreter.set_tensor(self._input_details[0]["index"], tensor)
            self._interpreter.invoke()
            prediction = self._interpreter.get_tensor(self._output_details[0]["index"])[0]
        else:
            prediction = self._model(tf.constant(tensor), training=False).numpy()[0]

        if prediction.shape[0] == 1:
            # Sigmoid output — probability of class index 1 (NO_MASK)
            no_mask_prob = float(prediction[0])
            mask_prob = 1.0 - no_mask_prob
            confidence = max(mask_prob, no_mask_prob)
            label = config.CLASS_LABELS[0] if mask_prob >= no_mask_prob else config.CLASS_LABELS[1]
        elif prediction.shape[0] == 3:
            # 3-Class Softmax output (MASK, NO_MASK, INCORRECT_MASK)
            class_idx = int(np.argmax(prediction))
            confidence = float(prediction[class_idx])
            label = config.CLASS_LABELS_3[class_idx]
        else:
            # 2-Class Softmax output
            class_idx = int(np.argmax(prediction))
            confidence = float(prediction[class_idx])
            label = config.CLASS_LABELS[class_idx]

        status = label if confidence >= threshold else "UNCERTAIN"
        detail = config.DETAIL_MAP.get(status, "")
        return status, confidence, detail

    # ------------------------------------------------------------------
    # Face Detection
    # ------------------------------------------------------------------
    def detect_faces(self, frame: np.ndarray) -> np.ndarray:
        """Run Haar Cascade face detection on a BGR frame.

        Returns
        -------
        np.ndarray
            Array of ``(x, y, w, h)`` rectangles.  Empty if no faces found.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=config.SCALE_FACTOR,
            minNeighbors=config.MIN_NEIGHBORS,
            minSize=config.MIN_FACE_SIZE,
        )
        return detections if len(detections) > 0 else np.array([])

    # ------------------------------------------------------------------
    # Full Pipeline
    # ------------------------------------------------------------------
    def detect_and_classify(
        self,
        frame: np.ndarray,
        threshold: float | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """Detect all faces in *frame*, classify each, and return results.

        Parameters
        ----------
        frame : np.ndarray
            Full BGR image / video frame.
        threshold : float, optional
            Override the instance-level confidence threshold.

        Returns
        -------
        tuple[list[dict], dict]
            ``(face_results, summary)`` where each face result contains
            ``box`` (normalised coordinates), ``status``, ``confidence``,
            and ``detail``.
        """
        threshold = threshold if threshold is not None else self.confidence_threshold
        frame_h, frame_w = frame.shape[:2]
        detections = self.detect_faces(frame)

        face_results: list[dict[str, Any]] = []

        if len(detections) > 0:
            for x, y, w, h in detections:
                face_crop = frame[y: y + h, x: x + w]
                status, confidence, detail = self.classify_face(face_crop, threshold)
                face_results.append({
                    "box": {
                        "x": round(x / frame_w, 4),
                        "y": round(y / frame_h, 4),
                        "w": round(w / frame_w, 4),
                        "h": round(h / frame_h, 4),
                    },
                    "status": status,
                    "confidence": round(confidence, 4),
                    "detail": detail,
                })
        else:
            # Fallback: classify the whole frame (for tightly-cropped uploads)
            status, confidence, detail = self.classify_face(frame, threshold)
            if confidence >= threshold and status != "UNCERTAIN":
                face_results.append({
                    "box": {"x": 0.05, "y": 0.05, "w": 0.9, "h": 0.9},
                    "status": status,
                    "confidence": round(confidence, 4),
                    "detail": detail,
                })

        summary = self.build_summary(face_results)
        return face_results, summary

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def build_summary(face_results: list[dict[str, Any]]) -> dict[str, str]:
        """Build an aggregate summary from individual face classification results."""
        total = len(face_results)
        if total == 0:
            return {"status": "NO_FACE", "detail": "No face detected in frame."}

        no_mask = sum(1 for f in face_results if f["status"] == "NO_MASK")
        incorrect = sum(1 for f in face_results if f["status"] == "INCORRECT_MASK")
        uncertain = sum(1 for f in face_results if f["status"] == "UNCERTAIN")

        if no_mask > 0:
            return {
                "status": "NO_MASK",
                "detail": f"{no_mask} of {total} without a mask.",
            }
        if incorrect > 0:
            return {
                "status": "INCORRECT_MASK",
                "detail": f"{incorrect} of {total} wearing mask improperly.",
            }
        if uncertain > 0:
            return {
                "status": "UNCERTAIN",
                "detail": f"{uncertain} of {total} need a clearer look.",
            }
        return {
            "status": "MASK",
            "detail": f"All {total} wearing a mask." if total > 1 else "Mask detected.",
        }

    @staticmethod
    def draw_label(
        frame: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
    ) -> None:
        """Draw a text label with a filled background rectangle on *frame*."""
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(frame, (x, max(0, y - th - 10)), (x + tw + 8, y), color, -1)
        cv2.putText(
            frame, text, (x + 4, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
        )
