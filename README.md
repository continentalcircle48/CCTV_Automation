# CCTV-Based Person Detection and Activity/Idle Classification

This project analyzes CCTV footage to automatically detect people, track their movements across frames, and classify their state as **Active** or **Idle** using a pure multi-signal statistical approach.

> For a concise architecture breakdown and quick command reference, see [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md).  
> For full methodology and benchmark tables, see [Detailed_overview.md](Detailed_overview.md) and [analysis_results.md](analysis_results.md).

## Experimental Results & Optimal Configuration

After testing 9 different YOLO models (v8, 11, and 26 across Nano, Small, and Medium sizes) and 4 different statistical configurations, the optimal setup is:
- **Model:** `yolo11m.pt` (YOLO11 Medium). It provides the necessary depth to detect distant, small subjects in CCTV footage, drastically reducing the time it takes the tracker to lock on.
- **Configuration:** `in_place_heavy_th0.15`
  - `ACTIVE_THRESHOLD`: `0.15`
  - `EMA_ALPHA`: `0.50`
  - `W_DISPLACEMENT`: `0.20` (20% focus on walking/running)
  - `W_ASPECT_VAR`: `0.20` (20% focus on crouching/bending)
  - `W_FRAME_DIFF`: `0.60` (60% focus on in-place manual labor like typing or hammering)

## Directory Structure

```text
├── data/
│   ├── raw_videos/          # Drop raw .mp4 CCTV footage here (gitignored)
│   └── processed_videos/    # Annotated output videos with bounding boxes & HUD (gitignored)
├── logs/                    # Per-frame & per-ID summary CSV logs (gitignored)
├── models/
│   └── weights/             # YOLO .pt weights, e.g. yolo11m.pt (gitignored)
├── src/
│   ├── main.py              # Core pipeline orchestrator & HUD renderer
│   ├── tracker.py           # YOLO person detection & ByteTrack tracking
│   ├── classifier.py        # Multi-signal fusion, EMA smoothing & grace period
│   ├── logger.py            # Per-frame and per-ID summary CSV exporter
│   ├── experiment.py        # Grid search runner across models & configs
│   └── calibrate_signals.py # Percentile stats helper for tuning signal caps
├── PROJECT_SUMMARY.md       # Short project summary, pipeline & command reference
├── Detailed_overview.md     # Detailed pipeline & math explanation
├── analysis_results.md      # Benchmark matrix across 9 YOLO models & 4 configs
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## How to Run the Project

1. **Install Dependencies:**
   Ensure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Add Raw Video (and Weights):**
   - Place your CCTV `.mp4` files into `data/raw_videos/`.
   - Place `yolo11m.pt` in `models/weights/` (or Ultralytics will auto-download it to `models/weights/yolo11m.pt` on first run).

3. **Run the Main Pipeline:**
   Processes every `.mp4` in `data/raw_videos/` using the default `yolo11m.pt` + `in_place_heavy_th0.15` configuration:
   ```bash
   python src/main.py
   ```
   *Outputs are saved to `data/processed_videos/<filename>.mp4`, `logs/<filename>.csv`, and `logs/<filename>_summary.csv`.*

4. **Run the Experiment Automator:**
   Tests multiple YOLO models and classifier configurations on the smallest `.mp4` in `data/raw_videos/` (edit `test_videos` in `src/experiment.py` to run on all videos):
   ```bash
   python src/experiment.py
   ```

5. **Calibrate Signal Caps (Optional):**
   Inspect signal percentiles from an exported per-frame CSV to calibrate `ASPECT_VAR_CAP` and `FRAME_DIFF_CAP` in `src/main.py`:
   ```bash
   python src/calibrate_signals.py logs/<filename>.csv
   ```

## How to Play Around and Tune

You can adapt this project for different environments (e.g., a hallway vs. an assembly line) by editing the tuning constants at the top of `src/main.py`:
- **To focus on walking (Hallways):** Increase `W_DISPLACEMENT` (e.g., `0.70`) and lower `W_ASPECT_VAR` / `W_FRAME_DIFF` (weights must sum to `1.0`).
- **To focus on manual labor (Desks/Workbenches):** Keep `W_FRAME_DIFF` high (e.g., `0.60`).
- **To reduce false positives:** Increase `ACTIVE_THRESHOLD` (e.g., from `0.15` to `0.25`) or raise `CONF_THRESHOLD` above `0.50`.
- **To change the model:** Update `MODEL_PATH` in `src/main.py` (e.g., `yolov8n.pt` for faster inference or `yolo26m.pt` for similar accuracy to `yolo11m.pt`).
