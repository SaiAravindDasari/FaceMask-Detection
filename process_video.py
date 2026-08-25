"""
Face Mask Detection — Video File Processor.

Processes a recorded video file (MP4, AVI, MOV) frame-by-frame, detects and
classifies all faces, writes an annotated output video, and optionally
exports a structured event log (CSV).

Usage
-----
::

    python process_video.py --input input.mp4
    python process_video.py --input input.mp4 --output output.mp4
    python process_video.py --input input.mp4 --export-log events.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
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
    p = argparse.ArgumentParser(description="Process video with Face Mask Detection")
    p.add_argument("--input", required=True, help="Path to input video file")
    p.add_argument("--output", default="annotated_output.mp4", help="Path to output video")
    p.add_argument("--model", default=config.MODEL_PATH, help="Path to trained Keras model")
    p.add_argument(
        "--threshold",
        type=float,
        default=config.DEFAULT_CONFIDENCE_THRESHOLD,
        help="Confidence threshold",
    )
    p.add_argument(
        "--export-log",
        default=None,
        help="Export timestamped event log to CSV file",
    )
    return p.parse_args()


def process_video(args: argparse.Namespace) -> None:
    """Process video file frame-by-frame with mask detection."""
    if not os.path.exists(args.input):
        logger.error("Input video not found: %s", args.input)
        sys.exit(1)

    detector = MaskDetector(
        model_path=args.model,
        confidence_threshold=args.threshold,
    )

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        logger.error("Could not open video: %s", args.input)
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    # Optional event log
    log_writer = None
    log_file = None
    if args.export_log:
        log_file = open(args.export_log, "w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_file)
        log_writer.writerow([
            "frame", "timestamp_sec", "face_idx", "status",
            "confidence", "x", "y", "w", "h",
        ])

    logger.info(
        "Processing '%s' (%d frames, %dx%d @ %.1f fps)",
        args.input, total_frames, width, height, fps,
    )

    # Try to use tqdm for progress bar
    try:
        from tqdm import tqdm
        progress = tqdm(total=total_frames, desc="Processing", unit="frame")
    except ImportError:
        progress = None

    start_time = time.time()
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            timestamp_sec = round(frame_idx / fps, 3)

            # Detect and classify
            face_results, summary = detector.detect_and_classify(frame, args.threshold)

            # Draw overlays
            for i, face in enumerate(face_results):
                box = face["box"]
                status = face["status"]
                confidence = face["confidence"]
                color = config.COLORS.get(status, (128, 128, 128))

                x = int(box["x"] * width)
                y = int(box["y"] * height)
                w = int(box["w"] * width)
                h = int(box["h"] * height)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                MaskDetector.draw_label(
                    frame, f"{status} {confidence:.0%}", x, y, color,
                )

                # Write event log
                if log_writer:
                    log_writer.writerow([
                        frame_idx, timestamp_sec, i + 1, status,
                        round(confidence, 4), box["x"], box["y"], box["w"], box["h"],
                    ])

            # Header overlay
            cv2.putText(
                frame,
                f"Frame: {frame_idx}/{total_frames} | Faces: {len(face_results)}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
            )

            out.write(frame)

            if progress:
                progress.update(1)
            elif frame_idx % 50 == 0 or frame_idx == total_frames:
                elapsed = time.time() - start_time
                proc_fps = frame_idx / elapsed if elapsed > 0 else 0
                logger.info(
                    "Processed %d/%d frames (%.1f fps)", frame_idx, total_frames, proc_fps,
                )
    finally:
        cap.release()
        out.release()
        if progress:
            progress.close()
        if log_file:
            log_file.close()

    total_time = time.time() - start_time
    logger.info("Video processing complete in %.1fs", total_time)
    logger.info("Output saved to: %s", args.output)
    if args.export_log:
        logger.info("Event log saved to: %s", args.export_log)


if __name__ == "__main__":
    process_video(parse_args())
