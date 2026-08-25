#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f "venv/bin/activate" ]; then
    echo "ERROR: Virtual environment not found at venv/"
    echo "Run: python3 -m venv venv && pip install -r requirements.txt"
    exit 1
fi

source venv/bin/activate
echo "Starting OpenCV Live Webcam Detector..."
echo "(Press 'q' or ESC in the camera window to exit)"
python detect_realtime.py "$@"
