"""
Face Mask Detection — RTSP CCTV & IP Camera Live Streamer.

Connects to IP security cameras, NVRs, or video streams (RTSP / HTTP / RTMP / webcam index),
runs real-time multi-subject face detection + mask classification, renders live HUD overlays,
and supports automated Webhook violation alerting and CSV audit logging.

Usage
-----
::

    # RTSP Camera Stream
    python stream_rtsp.py --rtsp rtsp://admin:password@192.168.1.100:554/live

    # Webhook Alerting on Violations
    python stream_rtsp.py --rtsp rtsp://192.168.1.50:554/h264 --webhook-url https://hooks.slack.com/services/...

    # Record Annotated Video & Export Event Log
    python stream_rtsp.py --rtsp rtsp://192.168.1.50:554/ch1 --output cctv_recorded.mp4 --export-log cctv_events.csv

    # Default Local Camera Test
    python stream_rtsp.py --rtsp 0
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import queue
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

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
    p = argparse.ArgumentParser(description="Real-time RTSP CCTV & IP Camera Face Mask Streamer")
    p.add_argument(
        "--rtsp",
        default="0",
        help="RTSP / HTTP stream URL or local webcam integer index (default: '0')",
    )
    p.add_argument("--model", default=config.MODEL_PATH, help="Path to trained Keras or TFLite model")
    p.add_argument(
        "--threshold",
        type=float,
        default=config.DEFAULT_CONFIDENCE_THRESHOLD,
        help=f"Confidence threshold (default: {config.DEFAULT_CONFIDENCE_THRESHOLD})",
    )
    p.add_argument("--output", default=None, help="Save annotated output video path (.mp4)")
    p.add_argument("--export-log", default=None, help="Path to export CSV compliance audit log")
    p.add_argument("--webhook-url", default=None, help="Webhook endpoint URL to POST violation alerts")
    p.add_argument(
        "--webhook-cooldown",
        type=float,
        default=5.0,
        help="Minimum seconds between consecutive webhook alerts (default: 5.0s)",
    )
    p.add_argument(
        "--reconnect-delay",
        type=float,
        default=config.RTSP_RECONNECT_DELAY_SEC,
        help="Seconds to wait before reconnecting on stream drop",
    )
    p.add_argument("--no-gui", action="store_true", help="Run in headless background mode without OpenCV GUI")
    return p.parse_args()


class RTSPFrameReader:
    """Threaded RTSP frame grabber with automatic reconnect and buffer dropping."""

    def __init__(self, stream_source: str | int, reconnect_delay: float = 3.0) -> None:
        self.stream_source = int(stream_source) if str(stream_source).isdigit() else str(stream_source)
        self.reconnect_delay = reconnect_delay
        self.frame_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=2)
        self.stopped = False
        self.connected = False
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)

    def start(self) -> RTSPFrameReader:
        self.thread.start()
        return self

    def _capture_loop(self) -> None:
        while not self.stopped:
            logger.info("Connecting to stream source: %s", self.stream_source)
            cap = cv2.VideoCapture(self.stream_source)
            if not cap.isOpened():
                logger.warning("Could not open stream. Retrying in %.1fs...", self.reconnect_delay)
                time.sleep(self.reconnect_delay)
                continue

            self.connected = True
            logger.info("Stream connection established!")

            while not self.stopped:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Stream frame read failed. Attempting reconnect...")
                    break

                # Keep only the newest frame to prevent lag
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put(frame)

            self.connected = False
            cap.release()
            if not self.stopped:
                time.sleep(self.reconnect_delay)

    def read(self, timeout: float = 2.0) -> np.ndarray | None:
        """Fetch the most recent frame from the queue."""
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self.stopped = True


def trigger_webhook_alert(webhook_url: str, violation_data: dict[str, Any]) -> None:
    """Send asynchronous HTTP POST alert to external webhook endpoint."""
    def _send() -> None:
        try:
            import urllib.request
            payload = json.dumps(violation_data).encode("utf-8")
            req = urllib.request.Request(
                webhook_url,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "FaceMask-CCTV-Alert/2.0"},
            )
            with urllib.request.urlopen(req, timeout=4) as response:
                logger.info("Webhook alert dispatched successfully: HTTP %d", response.status)
        except Exception as e:
            logger.error("Failed to dispatch webhook alert: %s", e)

    threading.Thread(target=_send, daemon=True).start()


def run_stream(args: argparse.Namespace) -> None:
    """Main RTSP stream processing loop."""
    print("=" * 65)
    print("  FACE MASK DETECTION — RTSP CCTV & IP CAMERA STREAMER")
    print(f"  Source: {args.rtsp} | Model: {args.model}")
    print("=" * 65 + "\n")

    detector = MaskDetector(model_path=args.model, confidence_threshold=args.threshold)
    reader = RTSPFrameReader(args.rtsp, reconnect_delay=args.reconnect_delay).start()

    # Optional CSV Audit Logger
    csv_file = None
    csv_writer = None
    if args.export_log:
        csv_file = open(args.export_log, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "timestamp", "frame_idx", "subject_idx", "status",
            "confidence", "box_x", "box_y", "box_w", "box_h",
        ])
        logger.info("Audit logging enabled: %s", args.export_log)

    # Optional Video Writer
    video_writer = None
    last_webhook_time = 0.0
    frame_idx = 0
    fps_timer = time.time()
    fps_counter = 0
    fps_display = 0.0

    logger.info("Starting stream processing. Press 'q' or ESC in GUI to exit.")

    try:
        while True:
            frame = reader.read(timeout=3.0)
            if frame is None:
                if reader.stopped:
                    break
                continue

            frame_idx += 1
            frame_h, frame_w = frame.shape[:2]

            # Lazy init video writer once resolution is known
            if args.output and video_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(args.output, fourcc, 25.0, (frame_w, frame_h))
                logger.info("Recording annotated video to: %s", args.output)

            # Detect & Classify
            face_results, summary = detector.detect_and_classify(frame, args.threshold)

            # Annotate Frame
            violation_detected = False
            for i, face in enumerate(face_results):
                box = face["box"]
                status = face["status"]
                conf = face["confidence"]
                color = config.COLORS.get(status, (128, 128, 128))

                x = int(box["x"] * frame_w)
                y = int(box["y"] * frame_h)
                w = int(box["w"] * frame_w)
                h = int(box["h"] * frame_h)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                MaskDetector.draw_label(frame, f"{status} {conf:.0%}", x, y, color)

                if status in ("NO_MASK", "INCORRECT_MASK"):
                    violation_detected = True

                if csv_writer:
                    csv_writer.writerow([
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                        frame_idx, i + 1, status, round(conf, 4),
                        box["x"], box["y"], box["w"], box["h"],
                    ])

            # Trigger Webhook Alert
            if violation_detected and args.webhook_url:
                now = time.time()
                if now - last_webhook_time >= args.webhook_cooldown:
                    last_webhook_time = now
                    alert_payload = {
                        "event": "SAFETY_VIOLATION",
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "source": str(args.rtsp),
                        "summary": summary,
                        "faces_count": len(face_results),
                        "violations": [f for f in face_results if f["status"] in ("NO_MASK", "INCORRECT_MASK")],
                    }
                    logger.warning("Safety Violation Detected! Triggering webhook alert...")
                    trigger_webhook_alert(args.webhook_url, alert_payload)

            # Write to output video
            if video_writer:
                video_writer.write(frame)

            # FPS calculation
            fps_counter += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps_display = fps_counter / elapsed
                fps_counter = 0
                fps_timer = time.time()

            # Render HUD
            cv2.rectangle(frame, (10, 10), (320, 75), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"RTSP Stream  |  FPS: {fps_display:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 100),
                1,
            )
            cv2.putText(
                frame,
                f"Status: {summary['status']} ({len(face_results)} subjects)",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            if not args.no_gui:
                cv2.imshow("Face Mask Detection — RTSP CCTV Stream", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

    finally:
        reader.stop()
        if video_writer:
            video_writer.release()
            logger.info("Video saved to: %s", args.output)
        if csv_file:
            csv_file.close()
            logger.info("Audit log saved to: %s", args.export_log)
        cv2.destroyAllWindows()
        logger.info("RTSP Streamer stopped.")


if __name__ == "__main__":
    run_stream(parse_args())
