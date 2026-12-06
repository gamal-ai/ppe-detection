"""YOLO detection wrapper with a stable application-facing result type."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from config import DETECTION_CONFIDENCE, MODEL_PATH


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    confidence: float
    track_id: Optional[int] = None

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


class PPEDetector:
    """Loads trained YOLO weights and converts predictions to Detection objects."""

    def __init__(
        self,
        weights: Union[str, Path] = MODEL_PATH,
        confidence: float = DETECTION_CONFIDENCE,
        image_size: int = 640,
    ) -> None:
        self.weights = Path(weights).expanduser().resolve()
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        if not self.weights.is_file():
            raise FileNotFoundError(
                f"Model weights were not found at {self.weights}. Train a model and "
                "save its best checkpoint as models/best.pt, or set PPE_MODEL_PATH."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Install the project requirements first."
            ) from exc
        self.model = YOLO(str(self.weights))
        names = self.model.names
        self.names = dict(names) if isinstance(names, dict) else dict(enumerate(names))

    def _convert(self, result) -> list[Detection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().tolist()
        classes = boxes.cls.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        ids = None
        if getattr(boxes, "id", None) is not None:
            ids = boxes.id.int().cpu().tolist()
        detections = []
        for index, (box, class_id, confidence) in enumerate(zip(xyxy, classes, confidences)):
            class_id = int(class_id)
            track_id = int(ids[index]) if ids is not None else None
            detections.append(
                Detection(
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    class_id=class_id,
                    class_name=str(self.names.get(class_id, f"class_{class_id}")),
                    confidence=float(confidence),
                    track_id=track_id,
                )
            )
        return detections

    def predict(self, image: np.ndarray, confidence: Optional[float] = None) -> list[Detection]:
        result = self.model.predict(
            source=image,
            conf=self.confidence if confidence is None else float(confidence),
            imgsz=self.image_size,
            verbose=False,
        )[0]
        return self._convert(result)

    def track(self, frame: np.ndarray, confidence: Optional[float] = None) -> list[Detection]:
        """Track video frames with Ultralytics' ByteTrack tracker."""
        result = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence if confidence is None else float(confidence),
            imgsz=self.image_size,
            verbose=False,
        )[0]
        return self._convert(result)

    def new_tracker(self) -> "PPEDetector":
        """Create isolated tracker state for one video or webcam session."""
        return PPEDetector(self.weights, self.confidence, self.image_size)
