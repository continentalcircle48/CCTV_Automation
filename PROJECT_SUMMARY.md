# Project Summary — CCTV Activity & Idle Classification

## Overview

This project automates person detection, multi-object tracking, and **Active vs. Idle** behavior classification on CCTV footage. Instead of relying on heavy action-recognition neural networks, it combines **YOLO + ByteTrack** for person tracking with a lightweight **multi-signal statistical classifier** designed to handle distant, low-resolution CCTV subjects and both walking and in-place manual labor.

---

## How It Works (Short Pipeline)

1. **Video Ingestion & Frame Sampling (`src/main.py`)**  
   Reads `.mp4` videos from `data/raw_videos/` via OpenCV (controlled by `FRAME_SKIP`, default `1`).

2. **Person Detection & Tracking (`src/tracker.py`)**  
   `PersonTracker` runs Ultralytics YOLO (`classes=[0]` person only, `CONF_THRESHOLD = 0.50`, `NMS_IOU = 0.45`) with `bytetrack.yaml` (`persist=True`) to assign a persistent `track_id` to each detected person across frames.

3. **30-Frame Sliding Window & Grace Period (`src/classifier.py`)**  
   `MotionClassifier` builds a 30-frame trajectory (`HISTORY_LENGTH = 30`) per person. During the first 30 frames, the label stays `Gathering...`. If a track briefly disappears (e.g., occlusion), its history is frozen for up to `GRACE_PERIOD = 15` frames instead of resetting.

4. **Three Motion Signals (`src/classifier.py`)**
   - **Normalized Displacement (`s_displacement`)**: Confidence-weighted sum of frame-to-frame centroid Euclidean distances divided by the bounding-box diagonal (normalizes for camera depth; captures walking/running).
   - **Aspect-Ratio Variance (`s_aspect_var`)**: Statistical variance of `bbox_w / bbox_h` over the window, soft-capped by `ASPECT_VAR_CAP` (captures crouching/bending).
   - **Frame-Difference Energy (`s_frame_diff`)**: Mean absolute pixel difference inside the person's cropped bounding box between consecutive frames, soft-capped by `FRAME_DIFF_CAP` (captures stationary manual work such as typing or hammering).

5. **Confidence-Weighted Fusion & EMA Smoothing (`src/classifier.py`)**  
   - Fuses the three signals and dampens low-confidence detections:  
     `raw_score = (w_displacement * s_displacement + w_aspect_var * s_aspect_var + w_frame_diff * s_frame_diff) * (0.5 + 0.5 * avg_conf)`
   - Smooths jitter with an Exponential Moving Average (`EMA_ALPHA = 0.50`):  
     `new_ema = alpha * raw_score + (1 - alpha) * prev_ema`
   - Assigns **`Active`** if `new_ema >= ACTIVE_THRESHOLD` (`0.15`), otherwise **`Idle`**.

6. **Overlay Rendering & CSV Export (`src/main.py`, `src/logger.py`)**  
   - Writes annotated videos (bounding boxes, track IDs, EMA scores, and a top-left HUD) to `data/processed_videos/`.
   - `ActivityLogger` exports per-frame diagnostics (`logs/<video>.csv`) and per-person aggregate stats (`logs/<video>_summary.csv`).

---

## Commands to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Main Pipeline
Place `.mp4` videos in `data/raw_videos/` and run (uses `yolo11m.pt` + `in_place_heavy_th0.15` by default):
```bash
python src/main.py
```
Outputs:
- Annotated video → `data/processed_videos/<video>.mp4`
- Per-frame CSV → `logs/<video>.csv`
- Per-ID summary CSV → `logs/<video>_summary.csv`

### 3. Run Experiment Grid Search
Tests configured YOLO models against 4 weight/threshold presets on the smallest video in `data/raw_videos/` (or all videos if `[:1]` is removed in `src/experiment.py`):
```bash
python src/experiment.py
```
Outputs are saved under per-experiment subdirectories in `data/processed_videos/<experiment_name>/` and `logs/<experiment_name>/`.

### 4. Calibrate Signal Caps
Inspect percentile distributions (`raw_aspect_var`, `raw_frame_diff`, `s_displacement`) from an existing per-frame CSV log to tune `ASPECT_VAR_CAP` and `FRAME_DIFF_CAP`:
```bash
python src/calibrate_signals.py logs/<video>.csv
```

---

## Default Optimal Configuration

Based on benchmarking 9 models (YOLOv8, YOLO11, YOLO26 across Nano, Small, Medium) and 4 classifier presets:
- **Model:** `models/weights/yolo11m.pt` (medium depth prevents frequent track drops on distant CCTV figures)
- **Preset (`in_place_heavy_th0.15`):** `W_DISPLACEMENT = 0.20`, `W_ASPECT_VAR = 0.20`, `W_FRAME_DIFF = 0.60`, `ACTIVE_THRESHOLD = 0.15`, `EMA_ALPHA = 0.50`

For full experimental findings and mathematical details, see [analysis_results.md](analysis_results.md) and [Detailed_overview.md](Detailed_overview.md).
