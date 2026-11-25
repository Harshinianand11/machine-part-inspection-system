from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "best.pt"
)

# Update these paths if your validation dataset has a different location.
IMAGE_DIR = PROJECT_ROOT / "data" / "patch_dataset" / "images" / "val"
LABEL_DIR = PROJECT_ROOT / "data" / "patch_dataset" / "labels" / "val"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "evaluation"
    / "error_analysis"
)

CLASS_NAMES = {
    0: "scratch",
    1: "dent"
}

CONF_THRESHOLD = 0.19
NMS_IOU_THRESHOLD = 0.45

# IoU required for a prediction to match a ground-truth box.
MATCH_IOU_THRESHOLD = 0.50

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}

CROP_PADDING = 20


# ============================================================
# DIRECTORY SETUP
# ============================================================

TP_CROP_DIR = OUTPUT_DIR / "true_positives" / "crops"
FP_CROP_DIR = OUTPUT_DIR / "false_positives" / "crops"
FN_CROP_DIR = OUTPUT_DIR / "false_negatives" / "crops"

VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"

for directory in [
    TP_CROP_DIR,
    FP_CROP_DIR,
    FN_CROP_DIR,
    VISUALIZATION_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# VALIDATION
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Validation image directory not found:\n{IMAGE_DIR}"
    )

if not LABEL_DIR.exists():
    raise FileNotFoundError(
        f"Validation label directory not found:\n{LABEL_DIR}"
    )


image_files = sorted(
    [
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    ]
)

if not image_files:
    raise RuntimeError("No validation images found.")

print("=" * 70)
print("VALIDATION ERROR ANALYSIS")
print("=" * 70)

print(f"Model       : {MODEL_PATH}")
print(f"Images      : {IMAGE_DIR}")
print(f"Labels      : {LABEL_DIR}")
print(f"Image count : {len(image_files)}")
print(f"Confidence  : {CONF_THRESHOLD}")
print(f"Prediction IoU : {NMS_IOU_THRESHOLD}")
print(f"Match IoU      : {MATCH_IOU_THRESHOLD}")

# Ensure every image has a corresponding label file.
missing_labels = [
    image_path
    for image_path in image_files
    if not (LABEL_DIR / f"{image_path.stem}.txt").exists()
]

if missing_labels:
    raise FileNotFoundError(
        "Missing annotation files for the following images:\n"
        + "\n".join(str(p) for p in missing_labels[:20])
    )


# ============================================================
# LOAD MODEL
# ============================================================

model = YOLO(str(MODEL_PATH))

print("\nModel loaded successfully.")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def yolo_to_xyxy(box, image_width, image_height):
    """
    Convert normalized YOLO coordinates:
        cx, cy, width, height

    Into pixel coordinates:
        x1, y1, x2, y2
    """

    cx, cy, bw, bh = box

    cx *= image_width
    cy *= image_height

    bw *= image_width
    bh *= image_height

    x1 = int(cx - bw / 2)
    y1 = int(cy - bh / 2)
    x2 = int(cx + bw / 2)
    y2 = int(cy + bh / 2)

    return [
        max(0, x1),
        max(0, y1),
        min(image_width - 1, x2),
        min(image_height - 1, y2)
    ]


def calculate_iou(box_a, box_b):
    """
    Calculate IoU between two boxes in xyxy format.
    """

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)

    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)

    intersection_width = max(
        0,
        intersection_x2 - intersection_x1
    )

    intersection_height = max(
        0,
        intersection_y2 - intersection_y1
    )

    intersection_area = (
        intersection_width * intersection_height
    )

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union_area = area_a + area_b - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def load_ground_truth(label_path, image_width, image_height):
    """
    Load YOLO-format annotations.

    Returns:
        List of dictionaries containing class_id and xyxy box.
    """

    ground_truths = []

    with open(label_path, "r") as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            values = line.split()

            if len(values) != 5:
                raise ValueError(
                    f"Invalid YOLO annotation in {label_path}, "
                    f"line {line_number}: {line}"
                )

            class_id = int(values[0])

            box = [
                float(values[1]),
                float(values[2]),
                float(values[3]),
                float(values[4])
            ]

            if class_id not in CLASS_NAMES:
                raise ValueError(
                    f"Unknown class ID {class_id} "
                    f"in {label_path}"
                )

            xyxy = yolo_to_xyxy(
                box,
                image_width,
                image_height
            )

            ground_truths.append({
                "class_id": class_id,
                "box": xyxy
            })

    return ground_truths


def extract_predictions(result):
    """
    Convert Ultralytics prediction results into a list
    of dictionaries.
    """

    predictions = []

    if result.boxes is None:
        return predictions

    for box in result.boxes:

        xyxy = box.xyxy[0].cpu().numpy().tolist()

        predictions.append({
            "class_id": int(box.cls.item()),
            "confidence": float(box.conf.item()),
            "box": [
                int(round(x))
                for x in xyxy
            ]
        })

    return predictions


def match_predictions(
    predictions,
    ground_truths,
    iou_threshold
):
    """
    Perform greedy one-to-one matching.

    Matching requires:
        1. Same class
        2. IoU >= threshold

    Predictions are processed in descending confidence order.

    Returns:
        matched_pairs
        unmatched_predictions
        unmatched_ground_truths
    """

    matched_pairs = []

    unmatched_predictions = []
    unmatched_ground_truths = []

    used_gt_indices = set()

    # High-confidence predictions get first opportunity
    # to match ground-truth objects.
    sorted_prediction_indices = sorted(
        range(len(predictions)),
        key=lambda index: predictions[index]["confidence"],
        reverse=True
    )

    for prediction_index in sorted_prediction_indices:

        prediction = predictions[prediction_index]

        best_gt_index = None
        best_iou = 0.0

        for gt_index, ground_truth in enumerate(ground_truths):

            if gt_index in used_gt_indices:
                continue

            # Class-aware matching.
            if (
                prediction["class_id"]
                != ground_truth["class_id"]
            ):
                continue

            iou = calculate_iou(
                prediction["box"],
                ground_truth["box"]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is not None
            and best_iou >= iou_threshold
        ):

            used_gt_indices.add(best_gt_index)

            matched_pairs.append({
                "prediction_index": prediction_index,
                "ground_truth_index": best_gt_index,
                "iou": best_iou
            })

        else:

            unmatched_predictions.append(
                prediction_index
            )

    for gt_index in range(len(ground_truths)):

        if gt_index not in used_gt_indices:
            unmatched_ground_truths.append(gt_index)

    return (
        matched_pairs,
        unmatched_predictions,
        unmatched_ground_truths
    )


def draw_box(
    image,
    box,
    color,
    label,
    thickness=2
):
    """
    Draw bounding box and label on image.
    """

    x1, y1, x2, y2 = box

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        thickness
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = 0.55
    text_thickness = 1

    (text_width, text_height), baseline = (
        cv2.getTextSize(
            label,
            font,
            font_scale,
            text_thickness
        )
    )

    label_y = max(y1, text_height + 5)

    cv2.rectangle(
        image,
        (
            x1,
            label_y - text_height - 5
        ),
        (
            x1 + text_width + 5,
            label_y + baseline
        ),
        color,
        -1
    )

    cv2.putText(
        image,
        label,
        (x1 + 2, label_y - 2),
        font,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA
    )


def save_crop(
    image,
    box,
    output_directory,
    filename
):
    """
    Save an object crop with configurable padding.
    """

    height, width = image.shape[:2]

    x1, y1, x2, y2 = box

    x1 = max(0, x1 - CROP_PADDING)
    y1 = max(0, y1 - CROP_PADDING)

    x2 = min(width, x2 + CROP_PADDING)
    y2 = min(height, y2 + CROP_PADDING)

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return

    output_path = output_directory / filename

    cv2.imwrite(
        str(output_path),
        crop
    )


def calculate_metrics(tp, fp, fn):

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return precision, recall, f1


# ============================================================
# MAIN ERROR ANALYSIS
# ============================================================

detailed_records = []

class_counts = {
    class_id: {
        "TP": 0,
        "FP": 0,
        "FN": 0
    }
    for class_id in CLASS_NAMES
}

total_images = len(image_files)

for image_index, image_path in enumerate(image_files, start=1):

    print(
        f"\n[{image_index}/{total_images}] "
        f"Processing {image_path.name}"
    )

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"WARNING: Could not read {image_path}")
        continue

    image_height, image_width = image.shape[:2]

    label_path = (
        LABEL_DIR
        / f"{image_path.stem}.txt"
    )

    ground_truths = load_ground_truth(
        label_path,
        image_width,
        image_height
    )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    result = model.predict(
        source=image,
        conf=CONF_THRESHOLD,
        iou=NMS_IOU_THRESHOLD,
        verbose=False
    )[0]

    predictions = extract_predictions(result)

    # --------------------------------------------------------
    # MATCHING
    # --------------------------------------------------------

    (
        matched_pairs,
        unmatched_prediction_indices,
        unmatched_gt_indices
    ) = match_predictions(
        predictions,
        ground_truths,
        MATCH_IOU_THRESHOLD
    )

    # --------------------------------------------------------
    # VISUALIZATION
    # --------------------------------------------------------

    annotated_image = image.copy()

    # True positives
    for pair in matched_pairs:

        prediction = predictions[
            pair["prediction_index"]
        ]

        ground_truth = ground_truths[
            pair["ground_truth_index"]
        ]

        class_id = prediction["class_id"]
        class_name = CLASS_NAMES[class_id]

        confidence = prediction["confidence"]
        iou = pair["iou"]

        class_counts[class_id]["TP"] += 1

        draw_box(
            annotated_image,
            prediction["box"],
            color=(0, 200, 0),
            label=(
                f"TP {class_name} "
                f"{confidence:.2f} "
                f"IoU:{iou:.2f}"
            )
        )

        crop_filename = (
            f"{image_path.stem}"
            f"_TP_{class_name}"
            f"_conf_{confidence:.2f}"
            f"_iou_{iou:.2f}.jpg"
        )

        save_crop(
            image,
            prediction["box"],
            TP_CROP_DIR,
            crop_filename
        )

        detailed_records.append({
            "image": image_path.name,
            "type": "TP",
            "class": class_name,
            "confidence": confidence,
            "iou": iou,
            "predicted_box": prediction["box"],
            "ground_truth_box": ground_truth["box"]
        })

    # --------------------------------------------------------
    # FALSE POSITIVES
    # --------------------------------------------------------

    for prediction_index in unmatched_prediction_indices:

        prediction = predictions[prediction_index]

        class_id = prediction["class_id"]
        class_name = CLASS_NAMES[class_id]

        confidence = prediction["confidence"]

        class_counts[class_id]["FP"] += 1

        draw_box(
            annotated_image,
            prediction["box"],
            color=(0, 0, 255),
            label=(
                f"FP {class_name} "
                f"{confidence:.2f}"
            )
        )

        crop_filename = (
            f"{image_path.stem}"
            f"_FP_{class_name}"
            f"_conf_{confidence:.2f}.jpg"
        )

        save_crop(
            image,
            prediction["box"],
            FP_CROP_DIR,
            crop_filename
        )

        detailed_records.append({
            "image": image_path.name,
            "type": "FP",
            "class": class_name,
            "confidence": confidence,
            "iou": None,
            "predicted_box": prediction["box"],
            "ground_truth_box": None
        })

    # --------------------------------------------------------
    # FALSE NEGATIVES
    # --------------------------------------------------------

    for gt_index in unmatched_gt_indices:

        ground_truth = ground_truths[gt_index]

        class_id = ground_truth["class_id"]
        class_name = CLASS_NAMES[class_id]

        class_counts[class_id]["FN"] += 1

        draw_box(
            annotated_image,
            ground_truth["box"],
            color=(0, 165, 255),
            label=f"FN {class_name}"
        )

        crop_filename = (
            f"{image_path.stem}"
            f"_FN_{class_name}.jpg"
        )

        save_crop(
            image,
            ground_truth["box"],
            FN_CROP_DIR,
            crop_filename
        )

        detailed_records.append({
            "image": image_path.name,
            "type": "FN",
            "class": class_name,
            "confidence": None,
            "iou": None,
            "predicted_box": None,
            "ground_truth_box": ground_truth["box"]
        })

    # --------------------------------------------------------
    # SAVE ANNOTATED IMAGE
    # --------------------------------------------------------

    visualization_path = (
        VISUALIZATION_DIR
        / image_path.name
    )

    cv2.imwrite(
        str(visualization_path),
        annotated_image
    )


# ============================================================
# SAVE DETAILED CSV
# ============================================================

details_csv = OUTPUT_DIR / "detailed_errors.csv"

with open(
    details_csv,
    "w",
    newline=""
) as file:

    fieldnames = [
        "image",
        "type",
        "class",
        "confidence",
        "iou",
        "predicted_box",
        "ground_truth_box"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(detailed_records)


# ============================================================
# SUMMARY METRICS
# ============================================================

summary_records = []

overall_tp = 0
overall_fp = 0
overall_fn = 0

for class_id, class_name in CLASS_NAMES.items():

    tp = class_counts[class_id]["TP"]
    fp = class_counts[class_id]["FP"]
    fn = class_counts[class_id]["FN"]

    precision, recall, f1 = calculate_metrics(
        tp,
        fp,
        fn
    )

    overall_tp += tp
    overall_fp += fp
    overall_fn += fn

    summary_records.append({
        "class": class_name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "F1": f1
    })


overall_precision, overall_recall, overall_f1 = (
    calculate_metrics(
        overall_tp,
        overall_fp,
        overall_fn
    )
)

summary_records.append({
    "class": "overall",
    "TP": overall_tp,
    "FP": overall_fp,
    "FN": overall_fn,
    "precision": overall_precision,
    "recall": overall_recall,
    "F1": overall_f1
})


# ============================================================
# SAVE SUMMARY CSV
# ============================================================

summary_csv = OUTPUT_DIR / "summary.csv"

with open(
    summary_csv,
    "w",
    newline=""
) as file:

    fieldnames = [
        "class",
        "TP",
        "FP",
        "FN",
        "precision",
        "recall",
        "F1"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(summary_records)


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("ERROR ANALYSIS SUMMARY")
print("=" * 70)

print(
    f"{'Class':<12}"
    f"{'TP':>8}"
    f"{'FP':>8}"
    f"{'FN':>8}"
    f"{'Precision':>12}"
    f"{'Recall':>12}"
    f"{'F1':>10}"
)

print("-" * 70)

for record in summary_records:

    print(
        f"{record['class']:<12}"
        f"{record['TP']:>8}"
        f"{record['FP']:>8}"
        f"{record['FN']:>8}"
        f"{record['precision']:>12.4f}"
        f"{record['recall']:>12.4f}"
        f"{record['F1']:>10.4f}"
    )

print("-" * 70)

print(f"\nTotal images processed: {total_images}")

print(f"Total TP: {overall_tp}")
print(f"Total FP: {overall_fp}")
print(f"Total FN: {overall_fn}")

print(f"\nDetailed CSV:")
print(details_csv)

print(f"\nSummary CSV:")
print(summary_csv)

print(f"\nVisualizations:")
print(VISUALIZATION_DIR)

print(f"\nFalse-positive crops:")
print(FP_CROP_DIR)

print(f"\nFalse-negative crops:")
print(FN_CROP_DIR)

print(f"\nTrue-positive crops:")
print(TP_CROP_DIR)

print("\nERROR ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)
