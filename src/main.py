"""
main.py — CCTV Activity Pipeline Orchestrator
==============================================
Improvements over v1:
  - FRAME_SKIP: process every N-th frame to improve throughput; tracker still
    receives correct FPS so timestamps and EMA stay calibrated.
  - Passes previous frame to the classifier for frame-difference energy computation.
  - On-screen HUD overlay: shows total / active / idle person counts per frame.
  - Prints a formatted per-video summary table to stdout on completion.
  - Exports both per-frame CSV and per-ID summary CSV via the upgraded logger.
"""

import cv2
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.tracker    import PersonTracker
from src.classifier import MotionClassifier
from src.logger     import ActivityLogger

# ============================================================
#  PATHS
# ============================================================
RAW_VIDEOS_DIR      = os.path.join(BASE_DIR, "data", "raw_videos")
PROCESSED_VIDEOS_DIR = os.path.join(BASE_DIR, "data", "processed_videos")
LOGS_DIR            = os.path.join(BASE_DIR, "logs")
MODEL_PATH          = os.path.join(BASE_DIR, "models", "weights", "yolo11m.pt")

# ============================================================
#  TUNING PARAMETERS  ← adjust these for your footage
# ============================================================
# Detection
CONF_THRESHOLD  = 0.50   # YOLO confidence floor (higher → fewer false positives)
NMS_IOU         = 0.45   # NMS IoU threshold (lower → stricter de-duplication)

# Frame sampling
FRAME_SKIP      = 1      # Process every N-th frame (1 = every frame, 2 = half rate …)
                          # Keep at 1 while tuning so you see the full signal range.
                          # Raise to 2–3 only after the Active/Idle balance looks correct.

# Classifier
HISTORY_LENGTH  = 30     # Sliding window in *processed* frames
EMA_ALPHA       = 0.50   # Raised from 0.30 → reacts within ~4-5 frames instead of ~10
ACTIVE_THRESHOLD = 0.15  # Lowered from 0.50 → reachable for a clearly walking person
GRACE_PERIOD    = 15     # Frames a track may be absent before history reset

# Signal fusion weights (must sum to 1.0)
W_DISPLACEMENT  = 0.20
W_ASPECT_VAR    = 0.20
W_FRAME_DIFF    = 0.60
ASPECT_VAR_CAP  = 0.02   # placeholder — replace with your calibrated value
FRAME_DIFF_CAP  = 0.03   # placeholder — replace with your calibrated value


# ============================================================
#  COLOUR PALETTE
# ============================================================
COLOR_ACTIVE    = (0,   220, 80)    # bright green
COLOR_IDLE      = (0,   60,  220)   # vivid red-blue
COLOR_GATHERING = (0,   200, 255)   # amber yellow
COLOR_HUD_BG    = (20,  20,  20)    # dark panel background


def _draw_hud(frame, total: int, active: int, idle: int, frame_idx: int, fps: float):
    """Render a semi-transparent HUD panel in the top-left corner."""
    video_time = frame_idx / fps
    lines = [
        f"Frame  : {frame_idx}",
        f"Time   : {video_time:.1f}s",
        f"People : {total}",
        f"Active : {active}",
        f"Idle   : {idle}",
    ]
    panel_w, line_h, pad = 200, 18, 6
    panel_h = len(lines) * line_h + pad * 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    for i, text in enumerate(lines):
        y = pad + (i + 1) * line_h
        cv2.putText(frame, text, (pad, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (220, 220, 220), 1, cv2.LINE_AA)


def process_video(
    input_video_path: str, 
    filename: str,
    model_path: str = MODEL_PATH,
    out_dir: str = PROCESSED_VIDEOS_DIR,
    log_dir: str = LOGS_DIR,
    w_disp: float = W_DISPLACEMENT,
    w_aspect: float = W_ASPECT_VAR,
    w_diff: float = W_FRAME_DIFF,
    active_thresh: float = ACTIVE_THRESHOLD,
    ema_alpha: float = EMA_ALPHA,
):
    output_video_path = os.path.join(out_dir, filename)
    csv_filename      = os.path.splitext(filename)[0] + ".csv"
    csv_log_path      = os.path.join(log_dir, csv_filename)

    print(f"\n{'='*60}")
    print(f"  Processing : {filename}")
    print(f"{'='*60}")

    # --- Initialise components ---
    tracker    = PersonTracker(model_path=model_path, conf=CONF_THRESHOLD, iou=NMS_IOU)
    classifier = MotionClassifier(
        history_length    = HISTORY_LENGTH,
        ema_alpha         = ema_alpha,
        active_threshold  = active_thresh,
        grace_period      = GRACE_PERIOD,
        w_displacement    = w_disp,
        w_aspect_var      = w_aspect,
        w_frame_diff      = w_diff,
        aspect_var_cap = ASPECT_VAR_CAP,
        frame_diff_cap = FRAME_DIFF_CAP,
    )

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"  ERROR: Cannot open {input_video_path}")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Output FPS is reduced by the frame-skip factor
    out_fps = max(1.0, src_fps / FRAME_SKIP)

    logger = ActivityLogger(output_file=csv_log_path, fps=src_fps)

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(output_video_path, fourcc, out_fps, (width, height))

    frame_idx    = 0          # absolute frame counter (all frames)
    proc_idx     = 0          # processed-frame counter
    prev_frame   = None       # kept for frame-diff energy

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # --- Frame-skip: only process every FRAME_SKIP-th frame ---
        if frame_idx % FRAME_SKIP != 0:
            continue

        proc_idx += 1

        # --- Detect & track ---
        detections = tracker.process_frame(frame)

        # --- Classify with multi-signal fusion ---
        annotated = classifier.update_states(
            detections,
            prev_frame=prev_frame,
            curr_frame=frame,
        )
        prev_frame = frame.copy()

        # --- Log ---
        logger.log_frame(frame_number=frame_idx, detections=annotated)

        # --- Render bounding boxes + labels ---
        active_count = idle_count = 0
        for det in annotated:
            x1, y1, x2, y2 = det["bbox"]
            track_id = det["id"]
            state    = det.get("state", "Gathering...")
            conf     = det.get("confidence", 0.0)

            if state == "Active":
                color = COLOR_ACTIVE
                active_count += 1
            elif state == "Idle":
                color = COLOR_IDLE
                idle_count += 1
            else:
                color = COLOR_GATHERING

            # Bounding box (rounded corners via 4 rectangles + ellipses trick)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cx, cy = det["centroid"]
            cv2.circle(frame, (cx, cy), 4, color, -1)

            # Label tag with confidence
            ema_str = ""
            diag = det.get("diagnostics", {})
            if "ema_score" in diag:
                ema_str = f" ema:{diag['ema_score']:.2f}"
            label = f"ID:{track_id} {state} ({conf:.2f}){ema_str}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            tag_y1 = max(y1 - lh - 6, 0)
            cv2.rectangle(frame, (x1, tag_y1), (x1 + lw + 4, y1), color, -1)
            cv2.putText(
                frame, label,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

        # --- HUD overlay ---
        _draw_hud(
            frame,
            total   = len(annotated),
            active  = active_count,
            idle    = idle_count,
            frame_idx = frame_idx,
            fps     = src_fps,
        )

        out.write(frame)

    cap.release()
    out.release()

    # --- Export logs ---
    df      = logger.export_to_csv()
    sum_df  = logger.export_summary()

    # --- Print summary table ---
    print(f"\n  Output video → {output_video_path}")
    if sum_df is not None and not sum_df.empty:
        print(f"\n  Per-person activity summary:")
        print(f"  {'ID':>4}  {'Active':>7}  {'Idle':>6}  {'% Active':>9}  {'Duration(s)':>11}")
        print(f"  {'-'*4}  {'-'*7}  {'-'*6}  {'-'*9}  {'-'*11}")
        for _, row in sum_df.iterrows():
            print(
                f"  {int(row['track_id']):>4}  "
                f"{int(row['active_frames']):>7}  "
                f"{int(row['idle_frames']):>6}  "
                f"{row['pct_active']:>8.1f}%  "
                f"{row['duration_s']:>10.1f}s"
            )
    print(f"\n  Done ✓\n")


if __name__ == "__main__":
    if not os.path.exists(RAW_VIDEOS_DIR):
        print(f"Directory {RAW_VIDEOS_DIR} does not exist. Please place your raw videos there.")
        sys.exit(1)

    video_files = [f for f in os.listdir(RAW_VIDEOS_DIR) if f.lower().endswith(".mp4")]

    if not video_files:
        print(f"No .mp4 files found in {RAW_VIDEOS_DIR}.")
        sys.exit(0)

    for filename in sorted(video_files):
        process_video(os.path.join(RAW_VIDEOS_DIR, filename), filename)