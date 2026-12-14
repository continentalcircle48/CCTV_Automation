"""
classifier.py — Multi-Signal Fusion Active/Idle Classifier
===========================================================
Improvements over v1:
  1. Three-signal fusion:
       a) Normalized accumulated displacement  (keeps long-range walking signal)
       b) Bounding-box aspect-ratio variance   (catches bending, crouching, arm raises)
       c) Frame-difference energy              (in-place activity: hammering, typing)
  2. Exponential Moving Average (EMA) smoothing replaces the brittle
     all-or-nothing smoothing window → reacts faster to genuine changes
     while suppressing noise.
  3. Confidence-weighted history updates — a shaky 0.50-conf box contributes
     proportionally less than a clean 0.95-conf detection.
  4. Re-ID grace period — when a track_id disappears for ≤ grace_period frames,
     its history is frozen (not deleted) so it resumes immediately on
     re-appearance instead of restarting the gathering phase.
"""

import math
from collections import deque

import numpy as np


class MotionClassifier:
    def __init__(
        self,
        history_length: int   = 30,
        ema_alpha: float       = 0.50,
        active_threshold: float = 0.15,
        grace_period: int      = 15,
        # Signal weights (must sum to 1.0)
        w_displacement: float  = 0.20,
        w_aspect_var: float    = 0.20,
        w_frame_diff: float    = 0.60,
        aspect_var_cap: float  = 0.10,   # NEW — soft-cap for aspect-ratio variance
        frame_diff_cap: float  = 0.03,   # NEW — soft-cap for mean crop diff (0-1 scale)
    ):
        """
        Args:
            history_length:   Sliding window length in frames for computing signals.
            ema_alpha:        EMA smoothing factor. Higher = reacts faster to changes,
                              lower = smoother but slower. Range [0, 1]. Default 0.30.
            active_threshold: Fused EMA score above which a person is "Active". [0, 1].
            grace_period:     Frames a track_id may be absent before its history is
                              cleared. Prevents cold-start after brief occlusions.
            w_displacement:   Weight for the normalized centroid-displacement signal.
            w_aspect_var:     Weight for the bbox aspect-ratio variance signal.
            w_frame_diff:     Weight for the frame-difference energy signal.
        """
        assert abs(w_displacement + w_aspect_var + w_frame_diff - 1.0) < 1e-6, \
            "Signal weights must sum to 1.0"

        self.history_length   = history_length
        self.ema_alpha        = ema_alpha
        self.active_threshold = active_threshold
        self.grace_period     = grace_period

        self.w_displacement = w_displacement
        self.w_aspect_var   = w_aspect_var
        self.w_frame_diff   = w_frame_diff
        self.aspect_var_cap = aspect_var_cap
        self.frame_diff_cap = frame_diff_cap

        # Per-track state ---------------------------------------------------
        # trajectories: track_id → deque of dicts {centroid, bbox, confidence}
        self.trajectories: dict[int, deque] = {}
        # ema_score:     track_id → float in [0, 1]; current smoothed activity score
        self.ema_scores: dict[int, float] = {}
        # finalized label
        self.states: dict[int, str] = {}
        # frame-diff history: track_id → deque of float (per-frame crop diff energy)
        self.diff_history: dict[int, deque] = {}
        # grace tracker: track_id → frames_since_last_seen
        self.missing_counter: dict[int, int] = {}

        # Diagnostic values for logging
        self.diagnostics: dict[int, dict] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_states(self, detections: list[dict], prev_frame=None, curr_frame=None) -> list[dict]:
        """
        Process one frame's detections, update histories, compute fused score,
        apply EMA, assign Active/Idle, and inject results back into each dict.

        Args:
            detections:  List of dicts from PersonTracker.process_frame().
            prev_frame:  Previous BGR frame (numpy array) for frame-diff energy.
                         If None, frame-diff signal is skipped this frame.
            curr_frame:  Current BGR frame (numpy array).

        Returns:
            The same detections list with 'state' and 'diagnostics' keys added.
        """
        current_ids: set[int] = set()

        for det in detections:
            track_id   = det["id"]
            centroid   = det["centroid"]
            bbox       = det["bbox"]
            conf       = det.get("confidence", 1.0)
            current_ids.add(track_id)

            # --- Initialize structures for new tracks (or resumed after grace) ---
            if track_id not in self.trajectories:
                self.trajectories[track_id]  = deque(maxlen=self.history_length)
                self.diff_history[track_id]  = deque(maxlen=self.history_length)
                self.ema_scores[track_id]    = 0.0
                self.states[track_id]        = "Gathering..."
                self.diagnostics[track_id]   = {}

            # Clear grace counter on re-appearance
            self.missing_counter.pop(track_id, None)

            # --- Confidence-weighted centroid: blend current with history-head ---
            # We still store the raw centroid but weight the signal computation
            self.trajectories[track_id].append({
                "centroid":   centroid,
                "bbox":       bbox,
                "confidence": conf,
            })

            # --- Frame-difference energy (optional, requires both frames) ---
            diff_energy = self._compute_frame_diff_energy(
                prev_frame, curr_frame, bbox
            )
            if diff_energy is not None:
                self.diff_history[track_id].append(diff_energy)

            # --- Classify only once we have a full history window ---
            if len(self.trajectories[track_id]) < self.history_length:
                det["state"]       = "Gathering..."
                det["diagnostics"] = {}
                continue

            # --- Compute the three signals ---
            s_disp     = self._signal_displacement(track_id, bbox)
            s_asp_var, raw_asp_var = self._signal_aspect_ratio_variance(track_id)
            s_diff, raw_diff = self._signal_frame_diff(track_id)

            # --- Confidence-weighted fusion ---
            # Soft confidence factor: blends between 50% weight (at conf=0) and
            # 100% weight (at conf=1).  This avoids the previous multiplicative
            # crush that could cut the score by 40–50% even for clear detections.
            avg_conf = float(np.mean([e["confidence"] for e in self.trajectories[track_id]]))
            conf_factor = 0.5 + 0.5 * avg_conf  # range [0.5, 1.0]

            raw_score = (
                self.w_displacement * s_disp
                + self.w_aspect_var * s_asp_var
                + self.w_frame_diff * s_diff
            ) * conf_factor  # soft dampen — never cuts score below 50%

            # --- EMA update ---
            prev_ema = self.ema_scores[track_id]
            new_ema  = self.ema_alpha * raw_score + (1 - self.ema_alpha) * prev_ema
            self.ema_scores[track_id] = new_ema

            # --- Final label ---
            state = "Active" if new_ema >= self.active_threshold else "Idle"
            self.states[track_id] = state

            # --- Store diagnostics for logging ---
            diag = {
                "s_displacement":   round(s_disp,    4),
                "s_aspect_var":     round(s_asp_var,  4),
                "s_frame_diff":     round(s_diff,     4),
                "raw_aspect_var":   round(raw_asp_var, 6),   # NEW — for calibration
                "raw_frame_diff":   round(raw_diff,    6),   # NEW — for calibration
                "avg_confidence":   round(avg_conf,   4),
                "raw_score":        round(raw_score,  4),
                "ema_score":        round(new_ema,    4),
            }
            self.diagnostics[track_id] = diag

            det["state"]       = state
            det["diagnostics"] = diag

        # --- Grace period / cleanup ---
        all_known_ids = set(self.trajectories.keys())
        missing_ids   = all_known_ids - current_ids

        for track_id in missing_ids:
            self.missing_counter[track_id] = self.missing_counter.get(track_id, 0) + 1
            if self.missing_counter[track_id] > self.grace_period:
                # Permanently gone — clean up
                self._remove_track(track_id)

        return detections

    # ------------------------------------------------------------------
    # Signal computation helpers
    # ------------------------------------------------------------------

    def _signal_displacement(self, track_id: int, current_bbox: tuple) -> float:
        """
        TOTAL accumulated centroid displacement over the history window,
        normalized by the bbox diagonal (depth-aware normalization for camera depth).

        FIX: Uses the *sum* of all step distances (like v1), not the per-step
        average. A person walking 5px/frame over 30 frames accumulates ~145px,
        which divided by a 150px diagonal gives ~0.97 — correctly near Active.
        The previous version divided by total_weight (sum of confidences ~20),
        yielding ~0.03, which could never exceed the Active threshold.

        Each step is confidence-weighted so shaky low-conf detections contribute
        proportionally less to the total.
        """
        history = self.trajectories[track_id]
        accumulated_dist = 0.0

        for i in range(1, len(history)):
            prev_entry = history[i - 1]
            curr_entry = history[i]
            step_dist  = math.dist(prev_entry["centroid"], curr_entry["centroid"])
            # Weight each step by the newer frame's confidence
            accumulated_dist += step_dist * curr_entry["confidence"]

        # Normalize by the bbox diagonal of the current detection (depth-aware)
        x1, y1, x2, y2 = current_bbox
        diagonal = math.dist((x1, y1), (x2, y2))
        diagonal = max(diagonal, 1.0)

        normalized = accumulated_dist / diagonal
        return min(normalized, 1.0)  # clamp to [0, 1]

    def _signal_aspect_ratio_variance(self, track_id: int) -> tuple[float, float]:
        """
        Variance of the bbox aspect ratio (w/h) over the history window.
        Activity like crouching, arm-raising, or bending changes the aspect
        ratio even when the centroid barely moves.
        Returns a value normalized to [0, 1] via a soft cap.
        """
        history = self.trajectories[track_id]
        ratios  = []

        for entry in history:
            x1, y1, x2, y2 = entry["bbox"]
            w = max(x2 - x1, 1)
            h = max(y2 - y1, 1)
            ratios.append(w / h)

        if len(ratios) < 2:
            return 0.0, 0.0

        raw_variance = float(np.var(ratios))
        normalized   = min(raw_variance / self.aspect_var_cap, 1.0)
        return normalized, raw_variance

    def _signal_frame_diff(self, track_id: int) -> tuple[float, float]:
        """
        Mean frame-difference energy from the diff_history deque.
        Values are already normalized per crop (0–1 range) when computed.
        Returns the mean, clamped to [0, 1].
        """
        if not self.diff_history[track_id]:
            return 0.0, 0.0
        raw_mean = float(np.mean(list(self.diff_history[track_id])))
        normalized = min(raw_mean / self.frame_diff_cap, 1.0)
        return normalized, raw_mean

    def _compute_frame_diff_energy(
        self, prev_frame, curr_frame, bbox: tuple
    ) -> float | None:
        """
        Compute the mean absolute pixel difference inside the person's crop
        between consecutive frames, normalized to [0, 1].
        Returns None if either frame is unavailable.
        """
        if prev_frame is None or curr_frame is None:
            return None

        x1, y1, x2, y2 = bbox
        # Guard against out-of-bounds crops
        h, w = curr_frame.shape[:2]
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, w), min(y2, h)

        if x2 <= x1 or y2 <= y1:
            return None

        crop_curr = curr_frame[y1:y2, x1:x2].astype(np.float32)
        crop_prev = prev_frame[y1:y2, x1:x2].astype(np.float32)

        diff = np.abs(crop_curr - crop_prev)
        # Normalize: max possible diff per pixel is 255
        energy = float(diff.mean()) / 255.0
        return energy

    def _remove_track(self, track_id: int):
        """Delete all stored state for a permanently gone track."""
        self.trajectories.pop(track_id, None)
        self.diff_history.pop(track_id, None)
        self.ema_scores.pop(track_id, None)
        self.states.pop(track_id, None)
        self.diagnostics.pop(track_id, None)
        self.missing_counter.pop(track_id, None)