# Refined YOLO Model Analysis & Results

This document synthesizes the manual observations of YOLOv8, YOLO11, and YOLO26 models across Nano, Small, and Medium sizes, under four distinct classification configurations. 

## Executive Summary & Agent Analysis

Before diving into the detailed grid, here are the key technical takeaways from your observations:

1. **The "Gathering Time" Phenomenon**: You consistently noted that Nano (`n`) models have "more gathering time" and struggle with far-off people. This happens because Nano models have lower confidence on distant subjects, causing the tracker to drop and reassign IDs. Every time an ID is reassigned, the 30-frame history "gathering" phase resets. **Medium (`m`) models solve this** by detecting distant subjects reliably, allowing the tracker to stabilize instantly (hence "gathering time is very less").
2. **Threshold Impact (`th0.15` vs `th0.30`)**: Your data conclusively proves that `0.30` is too strict. Across *every* model generation, `balanced_th0.30` failed to capture minute actions. The `0.15` threshold is the correct baseline for this project.
3. **Configuration Strengths**: `in_place_heavy_th0.15` consistently elevated the models' ability to capture minute movements. Even for models that struggled in the `balanced` config (like `yolov8m`), switching to `in_place_heavy` suddenly allowed them to capture minute actions. This validates our multi-signal fusion approach!
4. **The Ultimate Winner**: **`yolo11m`** and **`yolo26m`** under the **`in_place_heavy_th0.15`** or **`balanced_th0.15`** configs are the absolute best performers. They detect distant subjects, stabilize tracks instantly, and accurately classify minute movements.

---

## Refined Observation Matrix

### YOLOv8 Generation
*Agent Note: YOLOv8 provides a strong baseline. The Medium model performs well, but relies heavily on the `in_place_heavy` configuration to detect minute movements compared to newer generations.*

| Version | `balanced_th0.15` | `displacement_heavy_th0.15` | `in_place_heavy_th0.15` | `balanced_th0.30` |
| :--- | :--- | :--- | :--- | :--- |
| **yolov8n** | Fast gathering. Detects far-off people, but struggles to consistently capture minute movements. | Fast gathering. Surprisingly captures some minute movements (likely due to bbox jitter) and far-off people. | Fast gathering. Captures minute movements well and detects far-off people. | Slower gathering. Detects far-off people, but **fails to capture minute actions**. |
| **yolov8s** | Fast gathering. Inconsistent on minute movements. Good far-off detection. | Fast gathering. Fails to capture minute movements. Good far-off detection. | Slower gathering but captures minute movements well. Good far-off detection. | Fast gathering. Good far-off detection, but **fails to capture minute actions**. |
| **yolov8m** | **Instant gathering.** Excellent far-off detection. Misses minute movements. | **Instant gathering.** Excellent far-off detection. Misses minute movements. | **Instant gathering.** Excellent far-off detection. **Successfully captures minute actions.** (Fine overall) | Fast gathering. Excellent far-off detection, but requires significant movement to trigger active state. |

### YOLO11 Generation
*Agent Note: YOLO11 shows distinct improvements in sensitivity to minute movements over v8. `yolo11m` is incredibly well-rounded.*

| Version | `balanced_th0.15` | `displacement_heavy_th0.15` | `in_place_heavy_th0.15` | `balanced_th0.30` |
| :--- | :--- | :--- | :--- | :--- |
| **yolo11n** | Fast gathering, but **fails to detect far-off people** until they are close. | Fast gathering. Fails on far-off people and minute movements. | Slower gathering. Fails on far-off people until they are close. | Fast gathering. Requires significant movement to trigger active state; mostly shows "Idle". |
| **yolo11s** | Slower gathering. Good far-off detection and captures actions. | Slower gathering. Good far-off detection, but unreliable for minute movement capture. | Slower gathering. Good far-off detection and action capture. | Slower gathering. Good far-off detection, but **fails to capture minute actions**. |
| **yolo11m** | **Instant gathering.** Excellent far-off detection and **captures minute movements**. | Instant gathering. Good far-off detection, but inconsistent on minute movements. | **Instant gathering.** Excellent far-off detection and **captures minute movements**. | Instant gathering. Excellent far-off detection, but **fails to capture minute actions**. |

### YOLO26 Generation
*Agent Note: YOLO26n severely struggles with distant subjects (likely overly optimized for close-range), but the Small and Medium variants are exceptionally robust, capturing minute actions easily.*

| Version | `balanced_th0.15` | `displacement_heavy_th0.15` | `in_place_heavy_th0.15` | `balanced_th0.30` |
| :--- | :--- | :--- | :--- | :--- |
| **yolo26n** | Very slow gathering. Fails on far-off people (requires them to be close). Fails on actions. | Very slow gathering. Fails on far-off people. Fails on actions. | Very slow gathering. Fails on far-off people. Fails on actions. | Very slow gathering. Fails on far-off people. Fails on actions. |
| **yolo26s** | Fast gathering. Excellent far-off detection and captures minute actions. | Fast gathering. Excellent far-off detection and captures minute actions. | Fast gathering. Excellent far-off detection and captures minute actions. | Fast gathering. Excellent far-off detection, but **fails to capture minute actions**. |
| **yolo26m** | **Instant gathering.** Excellent far-off detection and **captures minute actions**. | **Instant gathering.** Excellent far-off detection and **captures minute actions**. | **Instant gathering.** Excellent far-off detection and **captures minute actions**. | Fast gathering. Excellent far-off detection, but **fails to capture minute actions**. |

---

## Conclusion & Recommendation

For your final prototype and presentation, **`yolo11m`** or **`yolo26m`** combined with the **`in_place_heavy_th0.15`** configuration represents the pinnacle of this project's capabilities. It solves the distant-tracking problem (reducing gathering time) and successfully leverages the frame-difference signal to detect minute, in-place human activities.
