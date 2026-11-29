 # Performance Optimization & Benchmark Results

## 1. Project Overview and Optimization Objective

`visitor-counter` is a CPU-only computer vision pipeline that detects, tracks, and recognizes unique human faces in recorded video files or live RTSP streams, logging entry and exit events to SQLite (`visitors.db`), structured JSON Lines (`events.jsonl`), human-readable logs (`events.log`), and JPEG face crops.

### Optimization Objective
The unmodified baseline processed a 2688×1520, 25.03 fps test video at **8.33 FPS** (0.33× real time, 181.35 s end-to-end), consuming **521.2 CPU-seconds**, **856 MB** peak RAM, and **6607.4 ms** median per-frame latency.

The optimization goal was to achieve real-time CPU processing throughput (≥ 25.03 FPS) and lower memory footprint and per-frame latency while strictly preserving:
- Original model weights (`yolov8n-face.onnx`, `w600k_mbf.onnx`).
- Existing CLI interfaces (`run.py`, `eval.py`) and configuration parameters (`config.json`).
- Output schemas (`visitors.db`, `events.jsonl`, `events.log`, `metrics.json`, and face crops).
- Exact visitor counting accuracy and event timestamps.

---

## 2. Test Environment and Methodology

### Test Environment (Verified Host Configuration)
- **Operating System:** Windows 11 (`Windows-11-10.0.26200-SP0`, AMD64)
- **CPU Architecture:** `AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD` — **4 physical cores / 8 logical cores** *(exact processor marketing SKU unavailable due to restricted CIM/WMI access in the sandbox)*
- **System Memory:** 15.7 GB RAM
- **Python:** 3.13.10
- **Inference & CV Stack:**
  - `onnxruntime==1.31.1` (`CPUExecutionProvider`)
  - `opencv-python-headless==4.14.0.94`
  - `numpy==2.3.5`
  - `psutil==7.2.2`

### Representative Benchmark Dataset
- **Video:** `record_20250620_190324.mp4` (from `data/Video Datasets/`)
- **Properties:** 2688×1520 resolution, 25.03 fps, 1502 total frames, 60.0 s duration
- **Default Config (`config.json`):** `detection_frame_skip=2`, `det_input_size=640`, `det_conf=0.5`, `min_face_px=32`, `track_max_age_s=1.0`, `exit_grace_s=2.0`, `registration_min_quality=0.5`, `match_threshold=0.4`, `num_threads=0`

> **Scope Note:** Although `data/Video Datasets/` contains 23 videos, all controlled benchmarking and correctness comparisons in this report were executed against the single representative video `record_20250620_190324.mp4`.

### Measurement Methodology
All benchmarks were collected using [eval.py](eval.py), which:
1. Cleans previous outputs in `--out` and launches `run.py` as an isolated child process.
2. Samples resident set size (RSS) and process CPU time every `0.2 s` via `psutil`.
3. Reads per-frame read-to-finished latency percentiles (`p50`, `p95`, `max`) and processing FPS from `metrics.json`.
4. Verifies output integrity and compares emitted events against `baseline.json` within a `±0.25 s` tolerance window.

For Phases 2, 3 (rejected), 4, 5, 6, and 7, **three controlled sequential runs** were executed per configuration and aggregated by **median** to account for Windows OS scheduling and dynamic CPU frequency scaling variance. Earlier initial single-run figures for the original baseline and Phase 1 are labeled explicitly as **historical initial measurements**.

> **Profiling Provenance Note:** Diagnostic metrics cited in this report that are not part of the standard `scorecard.json` schema—specifically the YOLO inference call counts (`513 → 244` and `1264 → 995` in Phase 4) and component runtime breakdown percentages (`~87%+` for YOLOv8n-face detection and `<1%` for ArcFace embedding)—were obtained via temporary in-session profiling/instrumentation rather than stored in `scorecard.json`.

---

## 3. Baseline Performance

The original unmodified baseline (saved in `baseline.json` and `out_baseline/`) produced the following historical initial measurement on `record_20250620_190324.mp4`:

| Metric | Original Baseline (Historical Initial Run) |
| --- | --- |
| **Frames Read / Processed** | 1502 / 1502 |
| **Processing Speed** | **8.33 FPS** (0.33× real time) |
| **End-to-End Runtime** | **181.35 s** |
| **Pipeline Runtime (`metrics.json`)** | 180.34 s |
| **CPU Time** | **521.2 CPU-s** (2.87 avg cores busy) |
| **Peak RAM (RSS)** | **856 MB** |
| **Frame Latency (p50 / p95 / max)** | 6607.4 ms / 8063.1 ms / 8679.4 ms |
| **Events / Visitors** | 6 events / 3 unique visitors |

### Identified Bottlenecks
1. **Per-call ORT session creation:** Initializing `onnxruntime.InferenceSession` inside `Detector.detect()` reconstructed the execution graph on every detection frame.
2. **Unnecessary full-frame PNG writes:** Saving uncompressed-scale 2688×1520 PNG frames (`3.2–3.9 MB` each) synchronously on entry/exit events added disk I/O stalls.
3. **Unconditional mirrored-frame fallback:** Running a second full YOLO pass on a horizontally flipped frame on every detection cycle where normal detection returned zero faces doubled YOLO inference cost across empty frames.
4. **CPU thread oversubscription:** `num_threads=0` defaulted to `os.cpu_count()` (8 logical cores) alongside `ORT_PARALLEL` execution mode, creating inter-op/intra-op contention on a 4-physical-core CPU.
5. **Oversized prefetch queue:** Buffering `PREFETCH_FRAMES = 48` uncompressed 2688×1520 BGR frames (~11.7 MB each) held ~450+ MB of excess frame RAM and kept frames waiting ~1.8 s in the queue before processing, dominating read-to-finish latency.
6. **Repeated letterbox canvas allocation:** Allocating a fresh `(640, 640, 3)` NumPy array via `np.full()` on every `Detector.detect()` call churned ~1.17 MB per inference (~1.16 GB across 995 calls).

---

## 4. Accepted Optimization Phases

### Phase 1: ONNX Runtime Session Reuse (`8c9dd40`)
- **Files Modified:** `vcount/detector.py`
- **Change:** Moved `ort.InferenceSession` creation, input name lookup, and anchor grid construction from per-call execution into `Detector.__init__()`.
- **Result (Historical Initial Single Run):**
  - Speed improved from **8.33 FPS (181.35 s)** to **19.42 FPS (78.32 s)** — a **2.33×** speedup.
  - *(Note: Detailed CPU-s, RSS, and latency breakdowns for this initial single run were not preserved in a separate output directory.)*

### Phase 2: Disable Unnecessary Full-Frame PNG Writes (`03475d5`)
- **Files Modified:** `vcount/store.py`, `vcount/pipeline.py`
- **Change:** Added `save_frames=False` default parameter to `Store.__init__()` and guarded both `save_frame()` call sites in `Pipeline.process()` as well as inside `Store.save_frame()`. Entry and exit face JPEG crops (`logs/entries/...` and `logs/exits/...`) remain enabled and unchanged.
- **Controlled 3-Run Result (`out_p2_1`–`out_p2_3`):**
  - **Median Speed:** 17.69 FPS (range: 17.33–19.27 FPS)
  - **Median End-to-End Time:** 85.97 s (range: 78.98–87.79 s)
  - **Median CPU Time:** 365.2 CPU-s
  - **Median Peak RAM:** 853 MB
  - *(Note: Although Phase 2 Run 1 reached 19.27 FPS / 78.98 s, thermal throttling across consecutive runs reduced the controlled 3-run median to 17.69 FPS.)*

### Phase 4: Context-Aware Mirrored-Frame Fallback Gating (`8af3af6`)
- **Files Modified:** `vcount/pipeline.py`
- **Change:** Replaced unconditional mirrored-frame detection on empty primary detections with a hybrid context-aware gating rule. Mirrored fallback executes only when at least one condition holds:
  1. Active tracks exist (`bool(self.tracker.tracks)`).
  2. A track was recently lost within the tracking window (`t - self.last_track_lost_t <= self.tracker.max_age_s`).
  3. Initial scene observation (`t <= 10.0`).
  4. Periodic background sweep once every 3 detection cycles (`self.det_cycle % 3 == 0`).
- **Mechanism Impact:** Reduced mirrored fallback inferences from **513 to 244** (−52.4%) and total YOLO calls from **1264 to 995** on `record_20250620_190324.mp4`, while preserving `unmirror()` coordinate mapping and minimum face-size filtering.
- **Controlled 3-Run Result (`out_p4b_1`–`out_p4b_3`):**
  - **Median Speed:** **26.71 FPS** (1.07× real time, range: 25.46–26.77 FPS)
  - **Median End-to-End Time:** **57.25 s** (range: 57.10–60.02 s)
  - **Median CPU Time:** **264.4 CPU-s**
  - **Median Peak RAM:** **~854 MB** (854 MB exact median; range: 852–855 MB)

### Phase 5: ONNX Runtime and OpenCV Thread Configuration (`eecffe0`)
- **Files Modified:** `vcount/models.py`, `vcount/detector.py`
- **Change:**
  - Updated `set_threads()` to resolve `num_threads=0` to physical cores (`psutil.cpu_count(logical=False)` = 4) rather than logical cores (`os.cpu_count()` = 8), setting `cv2.setNumThreads(n)`.
  - Added `_session_options(n)` configuring `intra_op_num_threads = n` (4), `inter_op_num_threads = 1`, and `execution_mode = ORT_SEQUENTIAL` (replacing `ORT_PARALLEL`).
  - Passed shared `SessionOptions` consistently into both `Detector` and `Embedder`.
- **Controlled 3-Run Result (`out_p5_1`–`out_p5_3`):**
  - **Median Speed:** **26.95 FPS** (range: 25.91–27.05 FPS)
  - **Median End-to-End Time:** **56.70 s** (range: 56.53–59.00 s)
  - **Median CPU Time:** **253.8 CPU-s** (−10.6 CPU-s / −4.0% vs Phase 4)
  - **Median Peak RAM:** **~854 MB** (854 MB exact median; range: 854–856 MB)

### Phase 6: Prefetch Queue Reduction from 48 to 8 (`6fdd6b0`)
- **Files Modified:** `vcount/pipeline.py`
- **Change:** Reduced `PREFETCH_FRAMES` from `48` to `8` (~0.32 s of 25 fps video). Strict FIFO ordering, blocking producer backpressure (`queue.put()`), and zero frame dropping were fully preserved.
- **Controlled 3-Run Result (`out_p6_1`–`out_p6_3`):**
  - **Median Speed:** **26.18 FPS** (range: 25.17–26.86 FPS)
  - **Median End-to-End Time:** **58.46 s** (range: 56.94–60.74 s)
  - **Median CPU Time:** **254.6 CPU-s**
  - **Median Peak RAM:** **~387 MB** (387 MB exact median, down from 854 MB — **−54.7% RAM**)
  - **Median p50 Latency:** **356.5 ms** (down from 1786.0 ms in Phase 5 — **−80.0%**)
  - **Median p95 Latency:** **609.8 ms** (down from 2835.5 ms in Phase 5 — **−78.5%**)
  - **Frames Processed:** All **1502** frames read and processed sequentially with zero drops.

### Phase 7: YOLO Letterbox Canvas Pre-Allocation (`33e4816`)
- **Files Modified:** `vcount/detector.py` (plus tracking `.onnx` model weights and `.gitignore` updates in final commit)
- **Change:** Allocated `self._canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)` once in `Detector.__init__()` and reused it in `Detector.detect()`. Because resized frames always occupy `canvas[:rh, :rw]` and `cv2.dnn.blobFromImage()` reads the canvas synchronously into a new float32 array, the bottom letterbox padding rows permanently remain `114` without buffer aliasing.
- **Controlled 3-Run Result (`out_p7_1`–`out_p7_3`):**
  - **Median Speed:** **25.65 FPS** (range: 25.22–26.14 FPS)
  - **Median End-to-End Time:** **59.55 s** (range: 58.45–60.70 s)
  - **Median CPU Time:** **251.7 CPU-s** (−2.9 CPU-s / −1.1% vs Phase 6)
  - **Median Peak RAM:** **~387 MB** (387 MB exact median; range: 384–388 MB)
  - **Median p50 Latency:** **374.4 ms** (range: 360.0–383.7 ms)
  - **Median p95 Latency:** **614.0 ms** (range: 599.6–615.7 ms)
  - **Correctness:** Passed in all three runs.
- **Interpretation:** Phase 7 eliminates 995 repeated `(640, 640, 3)` NumPy array allocations (~1.16 GB cumulative allocation churn) and yielded a small **2.9 CPU-second** reduction. However, its FPS (25.65 vs 26.18) and wall-time (59.55 s vs 58.46 s) differences fall completely within normal run-to-run scheduling/thermal variance (~1.7 FPS spread) on this machine; therefore, **no proven FPS improvement is claimed** over Phase 6.

---

## 5. Rejected Experiment: Phase 3 Recognition Embedding Cache

### Hypothesis
Skip redundant ArcFace (`w600k_mbf`) embedding evaluations on already-identified tracks when face crop quality or landmarks did not meaningfully change, caching prior embeddings on the track.

### Measured A/B Benchmark (3 Controlled Runs Each)
| Metric | Phase 2 Baseline (Median) | Phase 3 Cache Experiment (Median) | Delta |
| --- | --- | --- | --- |
| **Speed (FPS)** | **17.69** (17.33–19.27) | **13.18** (12.98–16.82) | **−4.51 FPS (−25.5%)** |
| **End-to-End Time (s)** | **85.97** (78.98–87.79) | **115.15** (90.47–116.81) | **+29.18 s (+33.9%)** |
| **CPU Time (CPU-s)** | **365.2** (345.3–374.4) | **460.0** (385.7–480.0) | **+94.8 CPU-s (+26.0%)** |
| **Peak RAM (MB)** | 853 | 853 | 0 MB |

### Reason for Rejection
Profiling showed that YOLOv8n-face detection dominates runtime (~87%+ of total wall time), whereas ArcFace embedding inference accounts for less than 1% of execution time on this workload. Reducing ArcFace calls (46 → 12) saved negligible CPU work while introducing additional Python-side cache bookkeeping overhead on every track update, which increased end-to-end runtime and CPU usage. The experiment was **fully reverted** before Phase 4.

---

## 6. Performance Comparison Tables

### Historical Initial Measurements (Single Run)
| Stage | Speed (FPS) | Speedup vs Baseline | End-to-End Time (s) | Notes |
| --- | --- | --- | --- | --- |
| **Original Baseline** (`baseline.json`) | 8.33 | 1.00× | 181.35 | Unmodified starting point |
| **Phase 1: ORT Session Reuse** | 19.42 | 2.33× | 78.32 | Initial single-run check |

### Controlled Three-Run Benchmarks (Median Across 3 Sequential Runs)
| Phase | Status | Median FPS | Speedup vs 8.33 FPS | Median Wall Time (s) | Median CPU Time (CPU-s) | Median Peak RAM (MB) | Median p50 Latency (ms) | Median p95 Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Phase 2** (Disable PNG writes) | Accepted | 17.69 | 2.12× | 85.97 | 365.2 | 853 | 2909.5 | 4485.6 |
| **Phase 3** (Embedding cache) | **Reverted** | 13.18 | 1.58× | 115.15 | 460.0 | 853 | 4011.4 | 4895.0 |
| **Phase 4** (Mirror fallback gating) | Accepted | 26.71 | 3.21× | 57.25 | 264.4 | ~854 | 1777.6 | 2818.6 |
| **Phase 5** (ORT/OpenCV threads) | Accepted | **26.95** | **3.24×** | **56.70** | 253.8 | ~854 | 1786.0 | 2835.5 |
| **Phase 6** (Prefetch queue 48→8) | Accepted | 26.18 | 3.14× | 58.46 | 254.6 | **~387** | **356.5** | **609.8** |
| **Phase 7** (Canvas pre-alloc) | **Accepted (Final)** | 25.65 | 3.08× | 59.55 | **251.7** | **~387** | 374.4 | 614.0 |

### Per-Run Spread (Phases 4–7)
- **Phase 4 (`out_p4b_1..3`):** FPS `25.46 / 26.77 / 26.71`, Wall `60.02 / 57.10 / 57.25 s`, CPU `271.9 / 263.2 / 264.4 CPU-s`
- **Phase 5 (`out_p5_1..3`):** FPS `25.91 / 26.95 / 27.05`, Wall `59.00 / 56.70 / 56.53 s`, CPU `258.7 / 253.1 / 253.8 CPU-s`
- **Phase 6 (`out_p6_1..3`):** FPS `25.17 / 26.18 / 26.86`, Wall `60.74 / 58.46 / 56.94 s`, CPU `262.0 / 254.6 / 250.8 CPU-s`, RSS `387 / 388 / 384 MB`
- **Phase 7 (`out_p7_1..3`):** FPS `25.22 / 25.65 / 26.14`, Wall `60.70 / 59.55 / 58.45 s`, CPU `256.2 / 251.0 / 251.7 CPU-s`, RSS `388 / 387 / 384 MB`

---

## 7. Correctness Verification

All correctness checks passed identically across all three runs of the final Phase 7 implementation (`out_p7_1`, `out_p7_2`, `out_p7_3`) on `record_20250620_190324.mp4`:

| Verification Item | Expected (Baseline) | Observed (Phase 7, All 3 Runs) | Result |
| --- | --- | --- | --- |
| **Frames Read & Processed** | 1502 / 1502 | 1502 / 1502 (zero drops) | **PASS** |
| **`eval.py` Output Check** | `passed: True` | `passed: True` | **PASS** |
| **Unique Visitors (`faces` table)** | 3 | 3 | **PASS** |
| **Total Events (`events` table)** | 6 | 6 | **PASS** |
| **Baseline Event Matching (`±0.25 s`)** | 6 / 6 | 6 / 6 matched | **PASS** |
| **`events.jsonl` Schema & Count** | 6 lines, 5 keys (`face_id`, `event`, `video_time_s`, `bbox`, `crop`) | 6 lines, exact 5-key schema | **PASS** |
| **Face Crop Images** | 6 JPEG crops | 6 / 6 exist and decode via `cv2.imread` | **PASS** |

### Verified Event Sequence (`record_20250620_190324.mp4`)
| Event Type | `face_id` | Video Timestamp (`video_time_s`) |
| --- | --- | --- |
| Entry | 2 | **8.07 s** |
| Entry | 1 | **8.31 s** |
| Exit | 1 | **14.38 s** |
| Exit | 2 | **15.02 s** |
| Entry | 3 | **41.46 s** |
| Exit | 3 | **49.45 s** |

> **Verification Scope Disclaimer:** These correctness results verify exact reproduction on `record_20250620_190324.mp4`. Multi-video accuracy or regression testing across all 23 videos in `data/Video Datasets/` was not performed in this benchmark suite.

---

## 8. Final Conclusions and Known Limitations

### Conclusions
1. **Real-Time Target Achieved:** Throughput on 2688×1520 CPU processing improved from **8.33 FPS** (181.35 s) to **25.65 FPS** median in Phase 7 (**3.08× speedup**, achieving real-time parity on 25.03 fps video; peaking at 26.95 FPS median in Phase 5).
2. **CPU Efficiency Doubled:** Total CPU time dropped by **51.7%**, from **521.2 CPU-s** in the original baseline to **251.7 CPU-s** in Phase 7.
3. **Memory & Latency Transformed:** Peak RSS dropped **54.8%** (**856 MB → 387 MB**), and median frame latency fell **94.3%** (**6607.4 ms → 374.4 ms**).
4. **Zero Correctness Regression:** All 6 events, 3 unique visitors, SQLite tables, JSONL records, and face crops matched the unmodified baseline within `0.25 s` (matching exact timestamps).

### Known Limitations
- **Single-Video Evaluation:** Quantitative speed and correctness validation covers `record_20250620_190324.mp4` only; behavior across the remaining 22 videos in the dataset is unmeasured here.
- **Run-to-Run Variance:** On a 4-physical-core laptop/desktop Windows environment, OS scheduling and thermal throttling introduce ~1.0–1.7 FPS run-to-run variance, which exceeds the sub-1% theoretical saving of micro-optimizations such as Phase 7 canvas reuse.
- **Remaining Compute Bottleneck:** `YOLOv8n-face` CPU inference still dominates execution time (~87% of pipeline wall time). Significantly higher throughput (>30–50 FPS) would require model-level changes (e.g., INT8 quantization, smaller `det_input_size`, or higher `detection_frame_skip`) or GPU/NPU execution providers.
- **Untested Modes in Phase 4–7 Benchmarks:** `--kill-after` crash recovery and `LiveSource` RTSP stream reconnection paths were not re-executed during the Phase 4–7 controlled benchmarks (though `Store._reconcile_jsonl()` and `LiveSource` logic remain unmodified).
