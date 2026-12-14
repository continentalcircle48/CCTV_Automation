import cv2
from ultralytics import YOLO


class PersonTracker:
    """
    Wraps a YOLO model + ByteTrack to detect and track persons across video frames.

    Improvements over v1:
    - Confidence threshold raised to 0.50 to reduce false positives.
    - NMS IoU threshold set to 0.45 to suppress duplicate overlapping boxes.
    - Exposes per-detection confidence score for downstream confidence-weighted
      classification.
    - Frame-skip is handled externally in main.py; this class processes whatever
      frame it receives, keeping concerns separated.
    """

    def __init__(self, model_path: str = "yolo11m.pt", conf: float = 0.50, iou: float = 0.45):
        """
        Args:
            model_path: Path to the YOLO .pt weights file.
            conf:       Minimum detection confidence score (0–1). Higher → fewer
                        false positives. Default 0.50.
            iou:        IoU threshold for Non-Maximum Suppression. Default 0.45.
        """
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou

    def process_frame(self, frame) -> list[dict]:
        """
        Run YOLO detection + ByteTrack on a single frame.

        Returns a list of detection dicts, each containing:
            id         (int)   – unique track ID assigned by ByteTrack
            bbox       (tuple) – (x1, y1, x2, y2) pixel coords
            centroid   (tuple) – (cx, cy) pixel coords
            confidence (float) – YOLO detection confidence [0, 1]
            bbox_w     (int)   – bounding box width  (pixels)
            bbox_h     (int)   – bounding box height (pixels)
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],          # class 0 = "person" only
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )

        detections: list[dict] = []

        if results[0].boxes.id is not None:
            boxes      = results[0].boxes.xyxy.cpu().numpy()
            track_ids  = results[0].boxes.id.int().cpu().tolist()
            confidences = results[0].boxes.conf.cpu().tolist()

            for box, track_id, conf_score in zip(boxes, track_ids, confidences):
                x1, y1, x2, y2 = box
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                w  = x2 - x1
                h  = y2 - y1

                detections.append({
                    "id":         track_id,
                    "bbox":       (x1, y1, x2, y2),
                    "centroid":   (cx, cy),
                    "confidence": round(conf_score, 4),
                    "bbox_w":     w,
                    "bbox_h":     h,
                })

        return detections