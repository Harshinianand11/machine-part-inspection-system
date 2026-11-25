import cv2
import numpy as np
from .schemas import Detection
from .model_registry import CLASS_NAMES


def extract_detections(result, thresholds):
    """
    Extracts detections from an Ultralytics Results object.

    Bounding boxes are returned in original-image pixel coordinates.
    """

    detections = []

    if result.boxes is None or len(result.boxes) == 0:
        return detections

    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)

    for box, confidence, class_id in zip(
        boxes, confidences, class_ids
    ):

        if class_id not in CLASS_NAMES:
            continue

        threshold = thresholds.get(class_id, 0.25)

        if confidence < threshold:
            continue

        detections.append(
            Detection(
                class_id=int(class_id),
                class_name=CLASS_NAMES[class_id],
                confidence=round(float(confidence), 4),
                bbox=[
                    round(float(value), 2)
                    for value in box
                ],
            )
        )

    return detections


def calculate_class_counts(detections):
    counts = {
        "scratch": 0,
        "dent": 0,
    }

    for detection in detections:
        counts[detection.class_name] += 1

    return counts


def annotate_image(image, detections):
    """
    Draws bounding boxes on an RGB image.
    Returns an RGB NumPy array.
    """

    annotated = np.array(image).copy()

    # BGR colors used by OpenCV, converted to RGB.
    colors = {
        "scratch": (255, 70, 70),
        "dent": (255, 165, 0),
    }

    for detection in detections:

        x1, y1, x2, y2 = map(
            int, detection.bbox
        )

        color = colors[detection.class_name]

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            thickness=2,
        )

        label = (
            f"{detection.class_name} "
            f"{detection.confidence:.2f}"
        )

        text_y = max(y1 - 10, 20)

        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return annotated


def apply_class_aware_nms(
    detections: list[Detection],
    iou_threshold: float = 0.45,
) -> list[Detection]:
    """
    Remove duplicate detections from overlapping tiles.

    NMS is performed independently for each class, so a scratch
    detection will not suppress a dent detection.
    """

    if not detections:
        return []

    kept = []

    class_ids = {d.class_id for d in detections}

    for class_id in class_ids:
        candidates = [
            d for d in detections
            if d.class_id == class_id
        ]

        candidates.sort(
            key=lambda detection: detection.confidence,
            reverse=True,
        )

        while candidates:
            best = candidates.pop(0)
            kept.append(best)

            remaining = []

            x1, y1, x2, y2 = best.bbox
            best_area = max(0, x2 - x1) * max(0, y2 - y1)

            for candidate in candidates:
                cx1, cy1, cx2, cy2 = candidate.bbox

                ix1 = max(x1, cx1)
                iy1 = max(y1, cy1)
                ix2 = min(x2, cx2)
                iy2 = min(y2, cy2)

                intersection = (
                    max(0, ix2 - ix1)
                    * max(0, iy2 - iy1)
                )

                candidate_area = (
                    max(0, cx2 - cx1)
                    * max(0, cy2 - cy1)
                )

                union = (
                    best_area
                    + candidate_area
                    - intersection
                )

                iou = intersection / union if union > 0 else 0

                if iou <= iou_threshold:
                    remaining.append(candidate)

            candidates = remaining

    return sorted(
        kept,
        key=lambda detection: detection.confidence,
        reverse=True,
    )

