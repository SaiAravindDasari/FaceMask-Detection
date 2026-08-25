# Face Mask Detection — Vision AI Screening System

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![TensorFlow 2.21](https://img.shields.io/badge/TensorFlow-2.21-orange)
![Accuracy 98.34%](https://img.shields.io/badge/accuracy-98.34%25-brightgreen)
![License: Educational](https://img.shields.io/badge/license-educational-lightgrey)

An end-to-end, industry-grade computer vision system to detect whether people are wearing face masks in real-time, powered by **TensorFlow** (MobileNetV2 Transfer Learning) and **OpenCV** (Face Localisation & Analytics).

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      TRAINING PIPELINE                      │
│                                                             │
│   dataset/              train_model.py         mask_model.h5│
│   ├── with_mask/    ──►  MobileNetV2      ──►  (98.34% Acc) │
│   └── without_mask/      Transfer Learning                  │
└─────────────────────────────────────────────────────────────┘
                              │
       ┌──────────────────────┼──────────────────────┐
       ▼                      ▼                      ▼
┌──────────────┐       ┌──────────────┐       ┌──────────────┐
│  Web App UI  │       │ Live Webcam  │       │ Video Files  │
│  index.html  │       │detect_realtime│      │process_video │
│(Browser Dash)│       │ (OpenCV GUI) │       │ (CCTV / MP4) │
└──────────────┘       └──────────────┘       └──────────────┘
                              │
                              ▼
                       ┌──────────────┐
                       │Edge & Mobile │
                       │export_tflite │
                       │ (2.57 MB Qt) │
                       └──────────────┘
```

### Code Organisation

```
src/
├── config.py      # Centralised configuration (env-var overridable)
└── detector.py    # Shared MaskDetector class (single source of truth)
```

All inference scripts (`app.py`, `detect_realtime.py`, `process_video.py`) import from `src.detector` — preprocessing, classification, and face detection logic is defined in **exactly one place**.

---

## 📊 Evaluation & Performance

Evaluated on 1,510 held-out validation samples:

| Metric | Mask Class | No-Mask Class | Overall |
|:-------|:----------:|:-------------:|:-------:|
| **Precision** | **99.59%** | **97.20%** | **98.37%** |
| **Recall** | **97.04%** | **99.61%** | **98.34%** |
| **F1-Score** | **98.29%** | **98.39%** | **98.34%** |
| **Samples** | 742 | 768 | **1,510** |

### ⚡ Inference Latency & Throughput Benchmark

Benchmarked on Intel CPU (128×128×3 RGB input):

| Model Format | Storage Size | Latency (P50) | Latency (P95) | Throughput (FPS) | Speedup |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Keras (`.h5` / `.keras`)** | 22.53 MB | 106.0 ms | 110.7 ms | 9.4 FPS | Baseline |
| **TFLite (`.tflite` Quantized)** | **2.57 MB** | **11.6 ms** | **12.3 ms** | **86.4 FPS** | **9.2× Faster (8.8× Smaller)** |

`MaskDetector` automatically detects and supports both `.h5` and `.tflite` model formats seamlessly.

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.9 – 3.12** (3.12 recommended)
- No GPU required (CPU inference is fast with MobileNetV2)

### 1. Environment Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt          # runtime only
pip install -r requirements-train.txt    # + training/evaluation tools
pip install -r requirements-dev.txt      # + testing tools
```

### 2. Launch the Interactive Web Dashboard

```bash
python app.py
```
Open **[http://localhost:5000](http://localhost:5000)** — features live camera, photo upload, 1-click sample tests, real-time analytics, sound alerts, and CSV export.

### 3. 1-Click Windows / macOS Launchers

- **Windows:** Double-click `run_web_app.bat` or `run_webcam.bat`
- **macOS/Linux:** `./run_web_app.sh` or `./run_webcam.sh`

### 4. Desktop OpenCV Webcam

```bash
python detect_realtime.py
```

### 5. RTSP CCTV & IP Camera Live Streamer (Enterprise Mode)

Connects to IP security cameras, NVRs, or video streams with automatic reconnection and Webhook violation alerts:

```bash
# Live RTSP stream
python stream_rtsp.py --rtsp rtsp://admin:password@192.168.1.100:554/live

# With Webhook alerts and audit CSV logging
python stream_rtsp.py --rtsp rtsp://192.168.1.50:554/ch1 --webhook-url https://hooks.slack.com/... --export-log cctv_events.csv
```

### 6. Process Video Files (CCTV / MP4)

```bash
python process_video.py --input footage.mp4 --output annotated.mp4 --export-log events.csv
```

### 7. Performance Benchmarking

```bash
python benchmark.py
```

### 8. Export for Edge & Mobile

```bash
python export_tflite.py --quantize    # TFLite (2.57 MB)
python export_onnx.py                 # ONNX (C++, C#, Rust, WebGPU)
```

### 9. Production Docker Deployment

```bash
docker compose up -d
```

### 10. Automated Tests (44 Tests)

```bash
python -m pytest tests/ -v
```

---

## 📂 Project Structure

```
FaceMask Detection/
├── src/
│   ├── config.py             # Centralised configuration (env-var overridable)
│   └── detector.py           # Shared MaskDetector class
├── tests/
│   ├── conftest.py           # Pytest fixtures (Flask client, synthetic images)
│   ├── test_unit.py          # Unit tests (preprocessing, classification, summary)
│   └── test_api.py           # API integration tests (in-memory Flask client)
├── app.py                    # Flask Inference Server (REST API + web dashboard)
├── index.html                # Web Dashboard (camera, upload, 1-click tests, CSV)
├── detect_realtime.py        # Desktop OpenCV Webcam Detector
├── process_video.py          # Video File Annotator (MP4/AVI + CSV event log)
├── train_model.py            # MobileNetV2 Training Pipeline
├── evaluate_model.py         # Evaluation & Visualisation Suite
├── export_tflite.py          # TensorFlow Lite Exporter (2.57 MB quantized)
├── export_onnx.py            # ONNX Model Exporter (cross-platform)
├── requirements.txt          # Runtime dependencies (pinned)
├── requirements-train.txt    # Training/evaluation extras
├── requirements-dev.txt      # Testing/dev tools
├── Dockerfile                # Production container (non-root, waitress, healthcheck)
├── docker-compose.yml        # Container orchestration with resource limits
├── .dockerignore             # Docker build context exclusions
├── .gitignore                # Git exclusions
├── run_web_app.bat / .sh     # 1-Click launchers
├── run_webcam.bat / .sh      # 1-Click webcam launchers
├── mask_model.h5             # Trained Keras model (23.6 MB)
├── mask_model.tflite         # Quantized TFLite model (2.57 MB)
└── dataset/
    ├── with_mask/            # ~3,725 positive images
    └── without_mask/         # ~3,828 negative images
```

---

## 🔧 Configuration

All parameters can be overridden via environment variables:

| Variable | Default | Description |
|:---------|:--------|:------------|
| `FMD_MODEL_PATH` | `mask_model.h5` | Path to trained model |
| `FMD_IMG_SIZE` | `128` | Input image dimension |
| `FMD_CONFIDENCE_THRESHOLD` | `0.65` | Minimum confidence for definitive classification |
| `FMD_HOST` | `0.0.0.0` | Server bind address |
| `FMD_PORT` | `5000` | Server port |
| `FMD_MAX_UPLOAD_MB` | `16` | Maximum upload size in MB |
| `FMD_LOG_LEVEL` | `INFO` | Python logging level |

---

## 📜 License

Educational and research use. Dataset subject to its respective Kaggle license.
