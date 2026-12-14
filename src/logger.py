"""
logger.py — Activity Logger
============================
Improvements over v1:
  - Uses video-relative timestamps (frame_idx / fps) instead of wall-clock
    time, making logs reproducible and aligned to the video timeline.
  - Logs full diagnostic columns from the multi-signal classifier so analysts
    can understand *why* each Active/Idle decision was made.
  - export_summary() generates a second, aggregated CSV (per track_id) with
    total active/idle frame counts and percentage, ready for dashboards.
"""

import os

import pandas as pd


class ActivityLogger:
    def __init__(self, output_file: str = "logs/tracking_data.csv", fps: float = 30.0):
        """
        Args:
            output_file: Path for the per-frame CSV log.
            fps:         Video frames-per-second, used to compute video timestamps.
        """
        self.output_file = output_file
        self.fps         = fps
        self.log_data: list[dict] = []

        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)

    def log_frame(self, frame_number: int, detections: list[dict]):
        """
        Append one frame's detections to the in-memory log.
        Only finalised states (Active / Idle) are recorded.
        """
        video_timestamp = round(frame_number / self.fps, 3)  # seconds into video

        for det in detections:
            state = det.get("state", "Gathering...")
            if state not in ("Active", "Idle"):
                continue  # skip gathering phase

            diag = det.get("diagnostics", {})

            self.log_data.append({
                "video_timestamp_s":    video_timestamp,
                "frame_number":         frame_number,
                "track_id":             det["id"],
                "centroid_x":           det["centroid"][0],
                "centroid_y":           det["centroid"][1],
                "bbox_x1":              det["bbox"][0],
                "bbox_y1":              det["bbox"][1],
                "bbox_x2":              det["bbox"][2],
                "bbox_y2":              det["bbox"][3],
                "confidence":           det.get("confidence", None),
                "state":                state,
                # --- diagnostic signals (populated when history is full) ---
                "s_displacement":       diag.get("s_displacement",  None),
                "s_aspect_var":         diag.get("s_aspect_var",    None),
                "s_frame_diff":         diag.get("s_frame_diff",    None),
                "raw_aspect_var":       diag.get("raw_aspect_var",  None),   # NEW
                "raw_frame_diff":       diag.get("raw_frame_diff",  None),   # NEW
                "avg_confidence":       diag.get("avg_confidence",  None),
                "raw_score":            diag.get("raw_score",       None),
                "ema_score":            diag.get("ema_score",       None),
            })

    def export_to_csv(self) -> pd.DataFrame | None:
        """
        Write the per-frame log to CSV and return the DataFrame.
        Returns None if no data was captured.
        """
        if not self.log_data:
            print("No data to log. Check if the video processed correctly.")
            return None

        df = pd.DataFrame(self.log_data)
        df.to_csv(self.output_file, index=False)
        print(f"[Logger] Per-frame log saved → {self.output_file}  ({len(df)} rows)")
        return df

    def export_summary(self) -> pd.DataFrame | None:
        """
        Generate a per-track-ID summary CSV with aggregate active/idle stats.
        Saved alongside the main CSV as <name>_summary.csv.

        Columns:
            track_id, total_frames, active_frames, idle_frames,
            pct_active, first_seen_s, last_seen_s, duration_s
        """
        if not self.log_data:
            return None

        df = pd.DataFrame(self.log_data)

        summary_rows = []
        for track_id, grp in df.groupby("track_id"):
            total   = len(grp)
            active  = int((grp["state"] == "Active").sum())
            idle    = int((grp["state"] == "Idle").sum())
            summary_rows.append({
                "track_id":      track_id,
                "total_frames":  total,
                "active_frames": active,
                "idle_frames":   idle,
                "pct_active":    round(active / total * 100, 2) if total else 0.0,
                "first_seen_s":  round(grp["video_timestamp_s"].min(), 3),
                "last_seen_s":   round(grp["video_timestamp_s"].max(), 3),
                "duration_s":    round(
                    grp["video_timestamp_s"].max() - grp["video_timestamp_s"].min(), 3
                ),
            })

        summary_df = pd.DataFrame(summary_rows).sort_values("track_id").reset_index(drop=True)

        base, _ = os.path.splitext(self.output_file)
        summary_path = base + "_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"[Logger] Summary log saved    → {summary_path}  ({len(summary_df)} persons)")
        return summary_df