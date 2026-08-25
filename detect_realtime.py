"""
Face Mask Detection — Real-Time Webcam Detector.

Standalone OpenCV script that opens your webcam, detects faces, and classifies
each one as MASK or NO_MASK using the trained model.

Usage
-----
::

    python detect_realtime.py                       # default webcam (index 0)
    python detect_realtime.py --camera 1            # secondary camera
    python detect_realtime.py --model mask_model.h5 # custom model path

Controls
--------
``q`` / ``ESC``
    Quit the application.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2

from src import config
from src.detector import MaskDetector

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Real-time face-mask detection")
    p.add_argument("--model", default=config.MODEL_PATH, help="Path to the trained Keras model")
    p.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    p.add_argument(
        "--threshold",
        type=float,
        default=config.DEFAULT_CONFIDENCE_THRESHOLD,
        help=f"Confidence threshold (default: {config.DEFAULT_CONFIDENCE_THRESHOLD})",
    )
    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    """Main detection loop."""
    detector = MaskDetector(
        model_path=args.model,
        confidence_threshold=args.threshold,
    )

    logger.info("Opening camera %d…", args.camera)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        logger.error("Could not open camera %d.", args.camera)
        sys.exit(1)

    logger.info("Camera ready. Press 'q' or ESC to quit.")

    fps_counter = 0
    fps_timer = time.time()
    fps_display = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to grab frame — exiting.")
                break

            # Detect and classify all faces
            detections = detector.detect_faces(frame)

            for x, y, w, h in (detections if len(detections) > 0 else []):
                face_crop = frame[y: y + h, x: x + w]
                status, confidence, _detail = detector.classify_face(
                    face_crop, args.threshold
                )
                color = config.COLORS.get(status, (128, 128, 128))

                # Bounding box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                # Label
                label_text = f"{status} {confidence:.0%}"
                MaskDetector.draw_label(frame, label_text, x, y, color)

            # FPS counter
            fps_counter += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps_display = fps_counter / elapsed
                fps_counter = 0
                fps_timer = time.time()

            face_count = len(detections) if len(detections) > 0 else 0
            cv2.putText(
                frame,
                f"FPS: {fps_display:.1f}  |  Faces: {face_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (50, 50, 50),
                2,
            )

            cv2.imshow("Face Mask Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # q or ESC
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Camera released. Stopped.")


if __name__ == "__main__":
    run(parse_args())
