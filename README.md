# Visitor Counter

Counts unique visitors in a recorded video file or a live RTSP stream by their faces, and logs persistent entry and exit events. This is a headless, CPU-only CLI application (no web frontend) built on ONNX Runtime and OpenCV.

## Features

- **CPU-Only Execution:** Runs end-to-end on CPU with ONNX Runtime (`CPUExecutionProvider`) and OpenCV, automatically tuning intra-op and OpenCV threads to physical CPU cores (`num_threads: 0`).
- **Face Detection with 5-Point Landmarks:** Uses `YOLOv8n-face` with pre-allocated letterbox canvas and context-aware mirrored-frame fallback gating to recover turned/angled faces without unnecessary double inference.
- **IoU Tracking & Quality-Gated Recognition:** Tracks faces across frames by bounding-box IoU and generates 512-D ArcFace (`w600k_mbf`) embeddings only when detector score, face size, Laplacian sharpness, and frontalness exceed `registration_min_quality`.
- **Visit State Machine:** Emits one `entry` (stamped at first sighting) and one `exit` (stamped at last sighting after `exit_grace_s` unseen) per visitor visit.
- **Persistent & Crash-Safe Outputs:** Writes SQLite (`visitors.db`), structured JSON Lines (`events.jsonl`), human-readable logs (`events.log`), JPEG face crops, and runtime metrics (`metrics.json`). Rerunning into an existing `--out` directory reloads known faces so returning visitors retain their `face_id`.
- **File & Live Stream Support:** Processes video files sequentially or consumes RTSP streams via a latest-frame reader with automatic reconnection and clean `SIGINT`/`SIGTERM` shutdown.

## Architecture and Processing Flow

```text
VideoSource / LiveSource ──► Prefetcher (FIFO depth = 8)
                                 │
                                 ▼ (every `detection_frame_skip`-th frame)
                     YOLOv8n-face Detector (+ context-aware mirror fallback)
                                 │
                                 ▼
                       Min Face Size Filter ──► IoU Tracker
                                                   │
                                                   ▼ (5-pt similarity warp + quality check)
                                            ArcFace Embedder (`w600k_mbf`)
                                                   │
                                                   ▼
                                         Cosine Gallery Match / Registration
                                                   │
                                                   ▼
                                       Visits State Machine (entry / exit)
                                                   │
                                                   ▼
                            Store (SQLite + events.jsonl + events.log + JPEG crops)
```

### Module Layout

```text
run.py                  CLI entry point, signal handling, metrics.json export
eval.py                 Benchmark & output-verification scorecard harness
config.json             Default pipeline thresholds and model paths
scripts/download_models.py  Downloads and verifies SHA-256 checksums of model weights
vcount/source.py        Video file (VideoSource) and RTSP live stream (LiveSource) readers
vcount/models.py        Model loading and physical-core ORT/OpenCV thread configuration
vcount/detector.py      YOLOv8n-face ONNX detector with persistent session & pre-allocated canvas
vcount/align.py         Umeyama 5-point similarity alignment and crop quality scoring
vcount/recognition.py   ArcFace 512-D embeddings and cosine-similarity visitor gallery
vcount/tracker.py       Greedy IoU bounding-box tracker
vcount/visits.py        Per-visitor entry/exit state tracking with grace-period expiration
vcount/pipeline.py      Prefetcher (depth 8), gated mirrored fallback, and frame loop
vcount/store.py         SQLite persistence, JSONL crash reconciliation, log writer, JPEG crops
```

## Installation

Requires Python 3.11+ (tested on Python 3.13.10).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Model Weights Setup

Both required ONNX model files (`models/yolov8n-face.onnx` and `models/w600k_mbf.onnx`) are already included in `models/`.

If the files are missing or you want to download and verify them from the pinned upstream sources with SHA-256 checks:

```bash
python scripts/download_models.py
```

## Videos

Download the dataset from https://drive.google.com/drive/folders/1ItGjsE9Txn2nJzQ8VAMUNOMkwaDMzCw8 (`Video Datasets` folder: 22 `record_20250620_*.mp4` recordings and `video_sample1.mp4`) into `data/` (for example, `data/Video Datasets/`). Video files are git-ignored.

## Execution

```bash
python run.py --source "data/Video Datasets/record_20250620_190324.mp4" --config config.json --out out/
```

*(If your videos are placed directly in `data/`, pass `--source data/record_20250620_190324.mp4`.)*

- `--source`: Path to a video file or an `rtsp://` stream URL.
- `--config`: Path to configuration JSON (default: `config.json`).
- `--out`: Output directory. Rerunning into an existing `--out` directory loads known visitors from `visitors.db` so returning faces preserve their `face_id`.
- A video file runs to completion and exits with code `0`; a live RTSP stream reconnects on drop and runs until `Ctrl+C` or `SIGTERM`, flushing pending events and `metrics.json`.

### Output Files (`--out` directory)

```text
events.jsonl            One JSON object per entry/exit event
events.log              Human-readable log: tracking, embedding, recognition, registration, entry, exit
visitors.db             SQLite database (`faces` and `events` tables)
metrics.json            Processing FPS, read/processed frame counts, latency percentiles, fps_by_tenth
logs/entries/YYYY-MM-DD/<face_id>_entry_<video_time_s>.jpg
logs/exits/YYYY-MM-DD/<face_id>_exit_<video_time_s>.jpg
```

Example `events.jsonl` record:

```json
{"face_id": 1, "event": "entry", "video_time_s": 8.31, "bbox": [1742, 44, 1782, 95], "crop": "logs/entries/2026-11-29/1_entry_8.31.jpg"}
```

- `visitors.db` schema:
  - `faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB)` (512 `float32` values)
  - `events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL, x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT)`

## Configuration (`config.json`)

| Key | Default | Meaning |
| --- | --- | --- |
| `num_threads` | `0` | CPU threads for ONNX Runtime and OpenCV (`0` = auto-detect physical cores). |
| `detection_frame_skip` | `2` | Run detection on every N-th frame (`1` = every frame). |
| `det_input_size` | `640` | Detector input size in pixels (must be a multiple of 32). |
| `det_conf` | `0.5` | Minimum detector confidence score. |
| `min_face_px` | `32` | Faces whose shorter side is smaller than this are ignored. |
| `track_max_age_s` | `1.0` | Seconds a track is kept without a matching detection. |
| `exit_grace_s` | `2.0` | Grace period before closing an unseen visit with an `exit` event. |
| `registration_min_quality` | `0.5` | Crop quality threshold (0–1): minimum of score, size, sharpness, and frontalness. |
| `match_threshold` | `0.4` | Minimum cosine similarity to match an existing visitor in the gallery. |
| `models` | `yolov8n-face.onnx`, `w600k_mbf.onnx` | Relative paths to detector and recognizer ONNX weights. |

## Evaluation (`eval.py`)

`eval.py` clears prior results in `--out`, runs `run.py` as a separate process, samples CPU and resident memory externally via `psutil`, reads per-frame latencies from `metrics.json`, validates output consistency, and prints a scorecard (saved to `out/scorecard.json`):

```bash
python eval.py --source "data/Video Datasets/record_20250620_190324.mp4" --config config.json --out out/
```

Options:
- `--save-baseline baseline.json`: Save scorecard and event timestamps as a reference baseline.
- `--baseline baseline.json`: Compare throughput speedup and verify event matching within `±0.25 s`.
- `--repeat N`: Concatenate the video `N` times back-to-back for endurance runs (requires `ffmpeg` on `PATH`).
- `--kill-after S`: Kill `run.py` without cleanup right after a DB write past `S` seconds, rerun into the same `--out`, and verify crash consistency.

## Benchmark Summary

Evaluated on `record_20250620_190324.mp4` (2688×1520, 25.03 fps, 1502 frames, 60.0 s) on a 4-physical-core / 8-logical-core Windows 11 CPU machine. See [RESULTS.md](RESULTS.md) for the full phase-by-phase breakdown, rejected Phase 3 experiment, and correctness evidence.

| Metric | Original Baseline (Historical Single Run) | Final Optimized — Phase 7 (3-Run Median) | Improvement |
| --- | --- | --- | --- |
| **Processing Speed** | 8.33 FPS (0.33× real time) | **25.65 FPS** (1.02× real time) | **3.08× faster** |
| **End-to-End Runtime** | 181.35 s | **59.55 s** | **−67.2%** |
| **CPU Time** | 521.2 CPU-s | **251.7 CPU-s** | **−51.7%** |
| **Peak Memory (RSS)** | 856 MB | **387 MB** | **−54.8%** |
| **Latency (p50 / p95)** | 6607.4 ms / 8063.1 ms | **374.4 ms / 614.0 ms** | **−94.3% / −92.4%** |
| **Output Correctness** | 6 events, 3 visitors | **6/6 baseline events matched (±0.25 s), `eval.py` PASS** | Unchanged |

> For full methodology, per-phase benchmarks (Phases 1, 2, 4, 5, 6, 7), and the reverted Phase 3 analysis, read **[RESULTS.md](RESULTS.md)**.

## Demo Video

`[Demo Video Placeholder — Link to be added upon upload]`

## Model Licences

- `w600k_mbf.onnx` (InsightFace `buffalo_s`): InsightFace's pretrained models are available for **non-commercial research purposes only**. See https://github.com/deepinsight/insightface#license.
- `yolov8n-face.onnx`: YOLOv8n-face by derronqi (https://github.com/derronqi/yolov8-face), GPL-3.0, built on Ultralytics YOLOv8 (AGPL-3.0). The ONNX export comes from https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn.

This project is a part of a hackathon run by https://katomaran.com
