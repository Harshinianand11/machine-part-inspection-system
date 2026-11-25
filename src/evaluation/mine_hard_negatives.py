from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "best.pt"
TRAIN_IMAGE_DIR = (
    ROOT / "data" / "patch_dataset" / "images" / "train"
)
TRAIN_LABEL_DIR = (
    ROOT / "data" / "patch_dataset" / "labels" / "train"
)
OUTPUT_DIR = (
    ROOT / "runs" / "evaluation" / "hard_negative_mining"
)
IMAGE_SIZE = 640
CONFIDENCE = 0.19
NMS_IOU = 0.45

# A predicted box overlapping a same-class ground-truth box
# with IoU >= this threshold is considered a potential TP.
MATCH_IOU = 0.50

# Additional padding around detected regions
CROP_PADDING = 0.15

# ============================================================
# UTILITIES
# ============================================================


def load_yolo_labels(label_path, image_width, image_height):
    """
    Read YOLO annotations and convert normalized xywh
    coordinates into absolute xyxy coordinates.
    """

    ground_truth = []

    if not label_path.exists():
        return ground_truth

    with open(label_path, "r") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            class_id = int(parts[0])

            x_center = float(parts[1]) * image_width
            y_center = float(parts[2]) * image_height

            width = float(parts[3]) * image_width
            height = float(parts[4]) * image_height

            x1 = x_center - width / 2
            y1 = y_center - height / 2

            x2 = x_center + width / 2
            y2 = y_center + height / 2

            ground_truth.append({
                "class_id": class_id,
                "box": [x1, y1, x2, y2]
            })

    return ground_truth


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union between two xyxy boxes.
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection_area = (
        intersection_width * intersection_height
    )

    area1 = (
        max(0, box1[2] - box1[0])
        * max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0])
        * max(0, box2[3] - box2[1])
    )

    union_area = area1 + area2 - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def classify_detection(predicted_box, predicted_class, ground_truth):
    """
    Determine whether the detection matches a same-class
    ground-truth object.

    Returns:
        status
        best_same_class_iou
        best_any_class_iou
    """

    best_same_class_iou = 0.0
    best_any_class_iou = 0.0

    best_any_class_id = None

    for gt in ground_truth:

        iou = calculate_iou(
            predicted_box,
            gt["box"]
        )

        if iou > best_any_class_iou:

            best_any_class_iou = iou
            best_any_class_id = gt["class_id"]

        if gt["class_id"] == predicted_class:

            best_same_class_iou = max(
                best_same_class_iou,
                iou
            )

    if best_same_class_iou >= MATCH_IOU:

        status = "TP_CANDIDATE"

    elif best_any_class_iou >= MATCH_IOU:

        status = "WRONG_CLASS_CANDIDATE"

    else:

        status = "FP_CANDIDATE"

    return (
        status,
        best_same_class_iou,
        best_any_class_iou,
        best_any_class_id
    )


def create_detection_crop(image, box, padding_ratio=0.15):
    """
    Crop a predicted detection with additional surrounding context.
    """

    image_height, image_width = image.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    box_width = x2 - x1
    box_height = y2 - y1

    padding_x = int(box_width * padding_ratio)
    padding_y = int(box_height * padding_ratio)

    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)

    x2 = min(image_width, x2 + padding_x)
    y2 = min(image_height, y2 + padding_y)

    return image[y1:y2, x1:x2]


# ============================================================
# MAIN
# ============================================================


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not TRAIN_IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Training image directory not found: "
            f"{TRAIN_IMAGE_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    CROP_DIR = OUTPUT_DIR / "false_positive_candidates"
    ANNOTATED_DIR = OUTPUT_DIR / "annotated_images"

    CROP_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp"
    }

    image_paths = sorted(
        [
            path
            for path in TRAIN_IMAGE_DIR.rglob("*")
            if path.suffix.lower() in image_extensions
        ]
    )

    if not image_paths:
        print("No training images found.")
        return

    model = YOLO(str(MODEL_PATH))

    class_names = model.names

    csv_path = OUTPUT_DIR / "detections.csv"

    total_detections = 0
    tp_candidates = 0
    fp_candidates = 0
    wrong_class_candidates = 0

    print("=" * 70)
    print("HARD NEGATIVE CANDIDATE MINING")
    print("=" * 70)

    print(f"Model      : {MODEL_PATH}")
    print(f"Images     : {len(image_paths)}")
    print(f"Confidence : {CONFIDENCE}")
    print(f"NMS IoU    : {NMS_IOU}")
    print(f"Match IoU  : {MATCH_IOU}")
    print(f"Output     : {OUTPUT_DIR}")

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "image",
            "detection_id",
            "predicted_class",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "status",
            "best_same_class_iou",
            "best_any_class_iou",
            "best_any_class",
            "crop_path"
        ])

        # Run inference on training images only
        results = model.predict(
            source=str(TRAIN_IMAGE_DIR),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=NMS_IOU,
            device="cpu",
            workers=0,
            stream=True,
            verbose=False
        )

        for result in results:

            image_path = Path(result.path)

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Could not read: {image_path}")
                continue

            image_height, image_width = image.shape[:2]

            label_path = (
                TRAIN_LABEL_DIR
                / f"{image_path.stem}.txt"
            )

            ground_truth = load_yolo_labels(
                label_path,
                image_width,
                image_height
            )

            annotated_image = image.copy()

            detections = result.boxes

            if detections is None or len(detections) == 0:
                continue

            image_has_detections = False

            for detection_id, detection in enumerate(detections):

                box = detection.xyxy[0].cpu().numpy()

                box = box.tolist()

                predicted_class = int(
                    detection.cls[0].item()
                )

                confidence = float(
                    detection.conf[0].item()
                )

                class_name = class_names[predicted_class]

                (
                    status,
                    same_class_iou,
                    any_class_iou,
                    best_any_class_id
                ) = classify_detection(
                    box,
                    predicted_class,
                    ground_truth
                )

                total_detections += 1

                if status == "TP_CANDIDATE":

                    tp_candidates += 1

                elif status == "FP_CANDIDATE":

                    fp_candidates += 1

                elif status == "WRONG_CLASS_CANDIDATE":

                    wrong_class_candidates += 1

                x1, y1, x2, y2 = map(int, box)

                # ------------------------------------------------
                # Draw predictions on original image
                # ------------------------------------------------

                if status == "TP_CANDIDATE":

                    box_color = (0, 255, 0)  # Green

                elif status == "FP_CANDIDATE":

                    box_color = (0, 0, 255)  # Red

                else:

                    box_color = (0, 165, 255)  # Orange

                cv2.rectangle(
                    annotated_image,
                    (x1, y1),
                    (x2, y2),
                    box_color,
                    2
                )

                text_label = (
                    f"{class_name} "
                    f"{confidence:.2f} "
                    f"{status}"
                )

                cv2.putText(
                    annotated_image,
                    text_label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    box_color,
                    1,
                    cv2.LINE_AA
                )

                # ------------------------------------------------
                # Save FP and wrong-class candidate crops
                # ------------------------------------------------

                crop_path = ""

                if status in {
                    "FP_CANDIDATE",
                    "WRONG_CLASS_CANDIDATE"
                }:

                    crop = create_detection_crop(
                        image,
                        box,
                        CROP_PADDING
                    )

                    crop_filename = (
                        f"{image_path.stem}"
                        f"_det{detection_id}"
                        f"_{class_name}"
                        f"_{confidence:.2f}"
                        f"_{status}.jpg"
                    )

                    crop_file = (
                        CROP_DIR / crop_filename
                    )

                    cv2.imwrite(
                        str(crop_file),
                        crop
                    )

                    crop_path = str(crop_file)

                # ------------------------------------------------
                # Write detection information to CSV
                # ------------------------------------------------

                writer.writerow([
                    image_path.name,
                    detection_id,
                    class_name,
                    round(confidence, 4),
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2),
                    status,
                    round(same_class_iou, 4),
                    round(any_class_iou, 4),
                    (
                        class_names[best_any_class_id]
                        if best_any_class_id is not None
                        else ""
                    ),
                    crop_path
                ])

                image_has_detections = True

            # Save annotated image only if it has predictions
            if image_has_detections:

                annotated_path = (
                    ANNOTATED_DIR
                    / image_path.name
                )

                cv2.imwrite(
                    str(annotated_path),
                    annotated_image
                )

            print(
                f"Processed: {image_path.name}"
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("MINING SUMMARY")
    print("=" * 70)

    print(f"Total detections       : {total_detections}")
    print(f"TP candidates          : {tp_candidates}")
    print(f"FP candidates          : {fp_candidates}")
    print(f"Wrong-class candidates : {wrong_class_candidates}")

    print("\nOutput directories:")
    print(f"FP crops      : {CROP_DIR}")
    print(f"Annotated     : {ANNOTATED_DIR}")
    print(f"CSV           : {csv_path}")

    print("\nHard-negative mining completed.")


if __name__ == "__main__":
    main()
