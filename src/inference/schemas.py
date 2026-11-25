from dataclasses import dataclass
from typing import Optional


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": [round(value, 2) for value in self.bbox],
        }


@dataclass
class InferenceResponse:
    model_id: str
    model_name: str
    image_width: int
    image_height: int
    inference_time_ms: float
    total_detections: int
    class_counts: dict
    detections: list[Detection]
    annotated_image: Optional[object] = None
    tiles_processed: int = 0

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "inference_time_ms": round(self.inference_time_ms, 2),
            "total_detections": self.total_detections,
            "class_counts": self.class_counts,
            "tiles_processed": self.tiles_processed,
            "detections": [
                detection.to_dict()
                for detection in self.detections
            ],
        }
