"""
Confidence Threshold Tuning for Machine Part Inspection
======================================================

Evaluates a trained YOLO model on validation patches by sweeping
confidence thresholds and calculating detection metrics.

Metrics:
    - Precision
    - Recall
    - F1-score
    - TP, FP, FN
    - Per-class and overall metrics

Matching:
    - Class-aware matching
    - IoU threshold = 0.50
    - Greedy one-to-one matching
    - Predictions sorted by confidence

Outputs:
    - threshold_sweep.csv
    - best_thresholds.json
    - overall_threshold_plot.png
    - classwise_threshold_plot.png

Run from project root:
    python src/evaluation/tune_confidence.py
"""

from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ultralytics import YOLO


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "best-yolo26s.pt"

DATASET_ROOT = PROJECT_ROOT / "data" / "patch_dataset"

VAL_IMAGES = DATASET_ROOT / "images" / "val"
VAL_LABELS = DATASET_ROOT / "labels" / "val"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "evaluation"
    / "yolo_26s_confidence_tuning_fine_tuned"
)

CLASS_NAMES = {
    0: "scratch",
    1: "dent"
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}

# Inference configuration
IMAGE_SIZE = 640

DEVICE = "cpu"

# Generate detections at a low confidence threshold.
# We will filter these cached detections during the sweep.
MIN_INFERENCE_CONFIDENCE = 0.001

NMS_IOU_THRESHOLD = 0.7

MAX_DETECTIONS = 300

# Ground-truth matching threshold
MATCH_IOU_THRESHOLD = 0.50

# Confidence thresholds to test
CONFIDENCE_THRESHOLDS = np.round(
    np.arange(0.01, 0.951, 0.01),
    3
)


# ============================================================
# 2. VALIDATE PATHS
# ============================================================

print("=" * 70)
print("MACHINE PART INSPECTION - CONFIDENCE THRESHOLD TUNING")
print("=" * 70)

print("\nProject root:", PROJECT_ROOT)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )

if not VAL_IMAGES.exists():
    raise FileNotFoundError(
        f"Validation images directory not found:\n{VAL_IMAGES}"
    )

if not VAL_LABELS.exists():
    raise FileNotFoundError(
        f"Validation labels directory not found:\n{VAL_LABELS}"
    )


# ============================================================
# 3. COLLECT VALIDATION IMAGES
# ============================================================

image_paths = sorted([
    path
    for path in VAL_IMAGES.iterdir()
    if path.suffix.lower() in IMAGE_EXTENSIONS
])

if not image_paths:
    raise RuntimeError(
        "No validation images found."
    )

print("\nValidation images:", len(image_paths))


# ============================================================
# 4. LOAD GROUND-TRUTH LABELS
# ============================================================

def load_yolo_labels(label_path, image_width, image_height):
    """
    Read YOLO normalized labels and convert them to xyxy coordinates.

    Format:
        class_id x_center y_center width height
    """

    ground_truth = []

    if not label_path.exists():
        raise FileNotFoundError(
            f"Missing label file: {label_path}"
        )

    with open(label_path, "r", encoding="utf-8") as file:

        lines = file.readlines()

    for line in lines:

        line = line.strip()

        if not line:
            continue

        values = line.split()

        if len(values) != 5:
            raise ValueError(
                f"Invalid YOLO annotation:\n"
                f"{label_path}\n"
                f"{line}"
            )

        class_id = int(values[0])

        x_center = float(values[1])
        y_center = float(values[2])
        width = float(values[3])
        height = float(values[4])

        x_center *= image_width
        y_center *= image_height

        width *= image_width
        height *= image_height

        x1 = x_center - width / 2
        y1 = y_center - height / 2

        x2 = x_center + width / 2
        y2 = y_center + height / 2

        ground_truth.append({
            "class_id": class_id,
            "bbox": np.array(
                [x1, y1, x2, y2],
                dtype=np.float32
            )
        })

    return ground_truth


# ============================================================
# 5. IOU CALCULATION
# ============================================================

def calculate_iou(box1, box2):
    """
    Calculate intersection over union between two xyxy boxes.
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(
        0.0,
        x2 - x1
    )

    intersection_height = max(
        0.0,
        y2 - y1
    )

    intersection = (
        intersection_width
        * intersection_height
    )

    area1 = max(
        0.0,
        box1[2] - box1[0]
    ) * max(
        0.0,
        box1[3] - box1[1]
    )

    area2 = max(
        0.0,
        box2[2] - box2[0]
    ) * max(
        0.0,
        box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# 6. LOAD MODEL
# ============================================================

print("\n========== LOADING MODEL ==========")

model = YOLO(str(MODEL_PATH))

print("Model loaded:", MODEL_PATH)
print("Model classes:", model.names)


# ============================================================
# 7. CACHE PREDICTIONS
# ============================================================

print("\n========== RUNNING INFERENCE ==========")

cached_predictions = {}

ground_truth_data = {}

for index, image_path in enumerate(image_paths, start=1):

    print(
        f"\rProcessing image "
        f"{index}/{len(image_paths)}: "
        f"{image_path.name}",
        end=""
    )

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Failed to read image: {image_path}"
        )

    image_height, image_width = image.shape[:2]

    # Load ground truth
    label_path = VAL_LABELS / (
        image_path.stem + ".txt"
    )

    ground_truth_data[image_path.name] = (
        load_yolo_labels(
            label_path,
            image_width,
            image_height
        )
    )

    # Run inference once per image.
    # Predictions will be reused across thresholds.
    results = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=MIN_INFERENCE_CONFIDENCE,
        iou=NMS_IOU_THRESHOLD,
        max_det=MAX_DETECTIONS,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    image_predictions = []

    if result.boxes is not None:

        boxes = result.boxes.xyxy.cpu().numpy()

        class_ids = (
            result.boxes.cls.cpu().numpy().astype(int)
        )

        confidences = (
            result.boxes.conf.cpu().numpy()
        )

        for box, class_id, confidence in zip(
            boxes,
            class_ids,
            confidences
        ):

            image_predictions.append({
                "class_id": int(class_id),
                "confidence": float(confidence),
                "bbox": box.astype(np.float32)
            })

    cached_predictions[image_path.name] = (
        image_predictions
    )

print("\n\nInference completed.")

print(
    "Total cached predictions:",
    sum(
        len(predictions)
        for predictions in cached_predictions.values()
    )
)


# ============================================================
# 8. MATCH PREDICTIONS TO GROUND TRUTH
# ============================================================

def evaluate_predictions(
    confidence_threshold,
    class_id=None
):
    """
    Evaluate predictions at a specific confidence threshold.

    If class_id is None:
        Calculate overall metrics across all classes.

    Otherwise:
        Calculate metrics for the specified class.

    Matching:
        - Same class
        - IoU >= MATCH_IOU_THRESHOLD
        - One prediction matches at most one GT
        - One GT matches at most one prediction
        - Predictions sorted by confidence
    """

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for image_name in cached_predictions:

        predictions = cached_predictions[image_name]

        ground_truth = ground_truth_data[image_name]

        # Filter by class
        if class_id is not None:

            predictions = [
                prediction
                for prediction in predictions
                if prediction["class_id"] == class_id
            ]

            ground_truth = [
                gt
                for gt in ground_truth
                if gt["class_id"] == class_id
            ]

        # Confidence filtering
        predictions = [
            prediction
            for prediction in predictions
            if prediction["confidence"]
            >= confidence_threshold
        ]

        # Highest-confidence predictions first
        predictions = sorted(
            predictions,
            key=lambda prediction: prediction["confidence"],
            reverse=True
        )

        matched_gt = set()

        image_tp = 0
        image_fp = 0

        for prediction in predictions:

            best_iou = 0.0
            best_gt_index = -1

            for gt_index, gt in enumerate(ground_truth):

                if gt_index in matched_gt:
                    continue

                # Class-aware matching
                if (
                    prediction["class_id"]
                    != gt["class_id"]
                ):
                    continue

                iou_score = calculate_iou(
                    prediction["bbox"],
                    gt["bbox"]
                )

                if iou_score > best_iou:

                    best_iou = iou_score
                    best_gt_index = gt_index

            if (
                best_gt_index >= 0
                and best_iou >= MATCH_IOU_THRESHOLD
            ):

                matched_gt.add(best_gt_index)

                image_tp += 1

            else:

                image_fp += 1

        image_fn = (
            len(ground_truth)
            - len(matched_gt)
        )

        total_tp += image_tp
        total_fp += image_fp
        total_fn += image_fn

    # Calculate metrics
    precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) > 0
        else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "confidence": confidence_threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn
    }


# ============================================================
# 9. RUN THRESHOLD SWEEP
# ============================================================

print("\n========== THRESHOLD SWEEP ==========")

records = []

for threshold in CONFIDENCE_THRESHOLDS:

    # Overall
    overall = evaluate_predictions(
        confidence_threshold=threshold
    )

    records.append({
        "class": "overall",
        **overall
    })

    # Per-class
    for class_id, class_name in CLASS_NAMES.items():

        class_metrics = evaluate_predictions(
            confidence_threshold=threshold,
            class_id=class_id
        )

        records.append({
            "class": class_name,
            **class_metrics
        })


results_df = pd.DataFrame(records)

print("\nThreshold sweep completed.")


# ============================================================
# 10. FIND OPTIMAL THRESHOLDS
# ============================================================

best_thresholds = {}

for class_name in [
    "overall",
    *CLASS_NAMES.values()
]:

    class_df = results_df[
        results_df["class"] == class_name
    ].copy()

    # Select threshold maximizing F1
    best_row = class_df.loc[
        class_df["f1"].idxmax()
    ]

    best_thresholds[class_name] = {
        "confidence_threshold": float(
            best_row["confidence"]
        ),

        "precision": float(
            best_row["precision"]
        ),

        "recall": float(
            best_row["recall"]
        ),

        "f1": float(
            best_row["f1"]
        ),

        "tp": int(best_row["tp"]),
        "fp": int(best_row["fp"]),
        "fn": int(best_row["fn"])
    }


# ============================================================
# 11. SAVE CSV
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

csv_path = OUTPUT_DIR / "threshold_sweep.csv"

results_df.to_csv(
    csv_path,
    index=False
)


# ============================================================
# 12. SAVE OPTIMAL THRESHOLDS
# ============================================================

json_path = OUTPUT_DIR / "best_thresholds.json"

with open(
    json_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        best_thresholds,
        file,
        indent=4
    )


# ============================================================
# 13. PLOT OVERALL METRICS
# ============================================================

overall_df = results_df[
    results_df["class"] == "overall"
]

plt.figure(figsize=(12, 7))

plt.plot(
    overall_df["confidence"],
    overall_df["precision"],
    label="Precision",
    linewidth=2
)

plt.plot(
    overall_df["confidence"],
    overall_df["recall"],
    label="Recall",
    linewidth=2
)

plt.plot(
    overall_df["confidence"],
    overall_df["f1"],
    label="F1-score",
    linewidth=3
)

best_overall = best_thresholds["overall"]

plt.axvline(
    best_overall["confidence_threshold"],
    linestyle="--",
    label=(
        f"Best F1 threshold = "
        f"{best_overall['confidence_threshold']:.2f}"
    )
)

plt.xlabel("Confidence Threshold")
plt.ylabel("Metric Score")

plt.title(
    "Overall Confidence Threshold Analysis"
)

plt.xticks(
    np.arange(0.0, 1.01, 0.05)
)

plt.ylim(0, 1)

plt.grid(True)

plt.legend()

plt.tight_layout()

overall_plot_path = (
    OUTPUT_DIR
    / "overall_threshold_plot.png"
)

plt.savefig(
    overall_plot_path,
    dpi=300
)

plt.close()


# ============================================================
# 14. PLOT CLASS-WISE F1
# ============================================================

plt.figure(figsize=(12, 7))

for class_name in CLASS_NAMES.values():

    class_df = results_df[
        results_df["class"] == class_name
    ]

    plt.plot(
        class_df["confidence"],
        class_df["f1"],
        label=f"{class_name} F1",
        linewidth=2
    )

    best = best_thresholds[class_name]

    plt.axvline(
        best["confidence_threshold"],
        linestyle="--",
        alpha=0.5
    )

plt.xlabel("Confidence Threshold")
plt.ylabel("F1-score")

plt.title(
    "Class-wise Confidence Threshold Analysis"
)

plt.xticks(
    np.arange(0.0, 1.01, 0.05)
)

plt.ylim(0, 1)

plt.grid(True)

plt.legend()

plt.tight_layout()

class_plot_path = (
    OUTPUT_DIR
    / "classwise_threshold_plot.png"
)

plt.savefig(
    class_plot_path,
    dpi=300
)

plt.close()


# ============================================================
# 15. PRINT RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("CONFIDENCE THRESHOLD TUNING RESULTS")
print("=" * 70)


for class_name, values in best_thresholds.items():

    print(f"\nClass: {class_name}")

    print(
        f"Optimal confidence : "
        f"{values['confidence_threshold']:.3f}"
    )

    print(
        f"Precision          : "
        f"{values['precision']:.4f}"
    )

    print(
        f"Recall             : "
        f"{values['recall']:.4f}"
    )

    print(
        f"F1-score           : "
        f"{values['f1']:.4f}"
    )

    print(
        f"TP                 : "
        f"{values['tp']}"
    )

    print(
        f"FP                 : "
        f"{values['fp']}"
    )

    print(
        f"FN                 : "
        f"{values['fn']}"
    )


# ============================================================
# 16. DISPLAY BEST THRESHOLDS
# ============================================================

print("\n")
print("=" * 70)
print("BEST THRESHOLD SUMMARY")
print("=" * 70)

summary_df = pd.DataFrame([
    {
        "class": class_name,
        **values
    }
    for class_name, values
    in best_thresholds.items()
])

print(
    summary_df.round(4).to_string(index=False)
)


# ============================================================
# 17. FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 70)
print("THRESHOLD TUNING COMPLETED")
print("=" * 70)

print("\nCSV:")
print(csv_path)

print("\nJSON:")
print(json_path)

print("\nOverall plot:")
print(overall_plot_path)

print("\nClass-wise plot:")
print(class_plot_path)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\n" + "=" * 70)