from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO
import torch


# ============================================================
# EXPERIMENT V4 - YOLO26s FINAL TEST EVALUATION
# Class-specific confidence thresholds
# ============================================================


# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

# Script location:
# project_root/src/evaluation/final_test_yolo26s_v4.py

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "best-yolo26s.pt"

DATASET_ROOT = ROOT / "data" / "patch_dataset"

IMAGE_DIR = DATASET_ROOT / "images" / "test"
LABEL_DIR = DATASET_ROOT / "labels" / "test"
DATA_YAML = DATASET_ROOT / "data.yaml"

OUTPUT_DIR = ROOT / "runs" / "evaluation" / "v4_yolo26s_final_test"
ANNOTATED_DIR = OUTPUT_DIR / "annotated"


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

CLASS_NAMES = {
    0: "scratch",
    1: "dent",
}

CONFIDENCE_THRESHOLDS = {
    0: 0.21,  # scratch
    1: 0.56,  # dent
}

IMAGE_SIZE = 640

# Lowest class-specific threshold
MIN_INFERENCE_CONF = min(CONFIDENCE_THRESHOLDS.values())

# YOLO NMS IoU
NMS_IOU_THRESHOLD = 0.45

# Ground-truth matching IoU
MATCHING_IOU_THRESHOLD = 0.50

# Automatically choose GPU or CPU
DEVICE = 0 if torch.cuda.is_available() else "cpu"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# VALIDATE PATHS
# ------------------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model checkpoint not found:\n{MODEL_PATH}"
    )

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Test image directory not found:\n{IMAGE_DIR}"
    )

if not LABEL_DIR.exists():
    raise FileNotFoundError(
        f"Test label directory not found:\n{LABEL_DIR}"
    )

if not DATA_YAML.exists():
    raise FileNotFoundError(
        f"Dataset YAML not found:\n{DATA_YAML}"
    )


# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------

print("=" * 70)
print("YOLO26s V4 - FINAL TEST EVALUATION")
print("=" * 70)

print("\nLoading model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded:", MODEL_PATH)
print("Model classes:", model.names)
print("Device:", DEVICE)

print("\nConfidence thresholds:")

for class_id, threshold in CONFIDENCE_THRESHOLDS.items():
    print(
        f"{CLASS_NAMES[class_id]}: {threshold:.2f}"
    )


# ------------------------------------------------------------
# GET TEST IMAGES
# ------------------------------------------------------------

image_paths = sorted([
    path
    for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in IMAGE_EXTENSIONS
])

print("\nTest images:", len(image_paths))

if not image_paths:
    raise RuntimeError("No test images found.")


# ------------------------------------------------------------
# IOU CALCULATION
# ------------------------------------------------------------

def calculate_iou(box1, box2):

    # Boxes are xyxy

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)

    intersection = (
        intersection_width * intersection_height
    )

    area1 = (
        max(0.0, box1[2] - box1[0])
        *
        max(0.0, box1[3] - box1[1])
    )

    area2 = (
        max(0.0, box2[2] - box2[0])
        *
        max(0.0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ------------------------------------------------------------
# LOAD GROUND-TRUTH LABELS
# ------------------------------------------------------------

def load_ground_truth(label_path, image_width, image_height):

    ground_truth = []

    if not label_path.exists():
        raise FileNotFoundError(
            f"Missing label file: {label_path}"
        )

    content = label_path.read_text().strip()

    # Empty label = image contains no annotated objects
    if not content:
        return ground_truth

    for line_number, line in enumerate(
        content.splitlines(),
        start=1
    ):

        values = line.strip().split()

        if len(values) != 5:
            raise ValueError(
                f"Invalid YOLO label format: "
                f"{label_path}, line {line_number}"
            )

        class_id = int(values[0])

        if class_id not in CLASS_NAMES:
            raise ValueError(
                f"Invalid class ID {class_id} "
                f"in {label_path}"
            )

        x_center = float(values[1])
        y_center = float(values[2])
        width = float(values[3])
        height = float(values[4])

        # Convert normalized xywh to pixel coordinates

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
            "box": [x1, y1, x2, y2],
            "matched": False,
        })

    return ground_truth


# ------------------------------------------------------------
# CLASS-AWARE GREEDY MATCHING
# ------------------------------------------------------------

def match_predictions(ground_truth, predictions):

    tp_per_class = {0: 0, 1: 0}
    fp_per_class = {0: 0, 1: 0}
    fn_per_class = {0: 0, 1: 0}

    for class_id in CLASS_NAMES:

        class_gt = [
            gt
            for gt in ground_truth
            if gt["class_id"] == class_id
        ]

        class_predictions = [
            pred
            for pred in predictions
            if pred["class_id"] == class_id
        ]

        # Highest confidence prediction first
        class_predictions.sort(
            key=lambda pred: pred["confidence"],
            reverse=True
        )

        for pred in class_predictions:

            best_iou = 0.0
            best_gt = None

            for gt in class_gt:

                if gt["matched"]:
                    continue

                iou = calculate_iou(
                    pred["box"],
                    gt["box"]
                )

                if iou > best_iou:

                    best_iou = iou
                    best_gt = gt

            if (
                best_gt is not None
                and best_iou >= MATCHING_IOU_THRESHOLD
            ):

                best_gt["matched"] = True

                tp_per_class[class_id] += 1

                pred["matched"] = True
                pred["iou"] = best_iou

            else:

                fp_per_class[class_id] += 1

                pred["matched"] = False
                pred["iou"] = best_iou

        fn_per_class[class_id] = sum(
            1
            for gt in class_gt
            if not gt["matched"]
        )

    return (
        tp_per_class,
        fp_per_class,
        fn_per_class,
    )


# ------------------------------------------------------------
# METRICS
# ------------------------------------------------------------

def calculate_metrics(tp, fp, fn):

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return precision, recall, f1


# ------------------------------------------------------------
# DRAW ANNOTATIONS
# ------------------------------------------------------------

def draw_annotations(
    image,
    ground_truth,
    predictions
):

    annotated = image.copy()

    # BGR colors
    TP_COLOR = (0, 255, 0)
    FP_COLOR = (0, 0, 255)
    FN_COLOR = (0, 255, 255)

    # Draw predictions
    for pred in predictions:

        x1, y1, x2, y2 = map(
            int,
            pred["box"]
        )

        class_id = pred["class_id"]
        confidence = pred["confidence"]

        if pred["matched"]:
            color = TP_COLOR
            status = "TP"
        else:
            color = FP_COLOR
            status = "FP"

        label = (
            f"{CLASS_NAMES[class_id]} "
            f"{confidence:.2f} {status}"
        )

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

    # Draw missed ground truths
    for gt in ground_truth:

        if gt["matched"]:
            continue

        x1, y1, x2, y2 = map(
            int,
            gt["box"]
        )

        class_id = gt["class_id"]

        label = f"{CLASS_NAMES[class_id]} FN"

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            FN_COLOR,
            2
        )

        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            FN_COLOR,
            1,
            cv2.LINE_AA
        )

    return annotated


# ------------------------------------------------------------
# EVALUATION
# ------------------------------------------------------------

all_tp = {0: 0, 1: 0}
all_fp = {0: 0, 1: 0}
all_fn = {0: 0, 1: 0}

detection_records = []
image_records = []

processed_images = 0

for image_path in tqdm(
    image_paths,
    desc="Evaluating test set"
):

    # --------------------------------------------------------
    # READ IMAGE
    # --------------------------------------------------------

    image = cv2.imread(str(image_path))

    if image is None:

        print(
            f"\nWARNING: Could not read image "
            f"{image_path.name}"
        )

        continue

    image_height, image_width = image.shape[:2]

    # --------------------------------------------------------
    # LOAD GROUND TRUTH
    # --------------------------------------------------------

    label_path = LABEL_DIR / (
        image_path.stem + ".txt"
    )

    ground_truth = load_ground_truth(
        label_path,
        image_width,
        image_height
    )

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    result = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=MIN_INFERENCE_CONF,
        iou=NMS_IOU_THRESHOLD,
        device=DEVICE,
        verbose=False
    )[0]

    predictions = []

    if result.boxes is not None:

        boxes = result.boxes.xyxy.cpu().numpy()

        confidences = (
            result.boxes.conf.cpu().numpy()
        )

        classes = (
            result.boxes.cls.cpu().numpy().astype(int)
        )

        for box, confidence, class_id in zip(
            boxes,
            confidences,
            classes
        ):

            if class_id not in CONFIDENCE_THRESHOLDS:
                continue

            # Apply class-specific confidence threshold
            threshold = CONFIDENCE_THRESHOLDS[class_id]

            if confidence < threshold:
                continue

            predictions.append({
                "class_id": class_id,
                "box": box.tolist(),
                "confidence": float(confidence),
                "matched": False,
                "iou": 0.0,
            })

    # --------------------------------------------------------
    # MATCH PREDICTIONS
    # --------------------------------------------------------

    tp, fp, fn = match_predictions(
        ground_truth,
        predictions
    )

    # --------------------------------------------------------
    # ACCUMULATE
    # --------------------------------------------------------

    for class_id in CLASS_NAMES:

        all_tp[class_id] += tp[class_id]
        all_fp[class_id] += fp[class_id]
        all_fn[class_id] += fn[class_id]

    processed_images += 1

    # --------------------------------------------------------
    # DETECTION CSV RECORDS
    # --------------------------------------------------------

    for pred in predictions:

        detection_records.append({
            "image": image_path.name,
            "class": CLASS_NAMES[pred["class_id"]],
            "class_id": pred["class_id"],
            "confidence": pred["confidence"],
            "threshold": CONFIDENCE_THRESHOLDS[
                pred["class_id"]
            ],
            "iou": pred["iou"],
            "status": (
                "TP" if pred["matched"] else "FP"
            ),
            "x1": pred["box"][0],
            "y1": pred["box"][1],
            "x2": pred["box"][2],
            "y2": pred["box"][3],
        })

    # --------------------------------------------------------
    # IMAGE SUMMARY RECORD
    # --------------------------------------------------------

    image_records.append({
        "image": image_path.name,
        "ground_truth_count": len(ground_truth),
        "prediction_count": len(predictions),
        "TP": sum(tp.values()),
        "FP": sum(fp.values()),
        "FN": sum(fn.values()),
    })

    # --------------------------------------------------------
    # SAVE ANNOTATED IMAGE
    # --------------------------------------------------------

    annotated_image = draw_annotations(
        image,
        ground_truth,
        predictions
    )

    output_image_path = (
        ANNOTATED_DIR / image_path.name
    )

    cv2.imwrite(
        str(output_image_path),
        annotated_image
    )


# ============================================================
# PER-CLASS RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("PER-CLASS TEST RESULTS")
print("=" * 70)

class_results = []

for class_id, class_name in CLASS_NAMES.items():

    tp = all_tp[class_id]
    fp = all_fp[class_id]
    fn = all_fn[class_id]

    precision, recall, f1 = calculate_metrics(
        tp,
        fp,
        fn
    )

    class_results.append({
        "class": class_name,
        "threshold": CONFIDENCE_THRESHOLDS[class_id],
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    })

    print(f"\nClass: {class_name}")
    print(f"Threshold : {CONFIDENCE_THRESHOLDS[class_id]:.2f}")
    print(f"TP        : {tp}")
    print(f"FP        : {fp}")
    print(f"FN        : {fn}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1        : {f1:.4f}")


# ============================================================
# OVERALL RESULTS
# ============================================================

total_tp = sum(all_tp.values())
total_fp = sum(all_fp.values())
total_fn = sum(all_fn.values())

overall_precision, overall_recall, overall_f1 = (
    calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )
)

print("\n")
print("=" * 70)
print("OVERALL TEST RESULTS")
print("=" * 70)

print(f"Processed images : {processed_images}")
print(f"TP               : {total_tp}")
print(f"FP               : {total_fp}")
print(f"FN               : {total_fn}")
print(f"Precision        : {overall_precision:.4f}")
print(f"Recall           : {overall_recall:.4f}")
print(f"F1               : {overall_f1:.4f}")


# ============================================================
# SAVE REPORTS
# ============================================================

class_results_df = pd.DataFrame(class_results)

overall_results_df = pd.DataFrame([{
    "model": "YOLO26s",
    "experiment": "V4",
    "split": "test",
    "imgsz": IMAGE_SIZE,
    "nms_iou": NMS_IOU_THRESHOLD,
    "matching_iou": MATCHING_IOU_THRESHOLD,
    "scratch_threshold": CONFIDENCE_THRESHOLDS[0],
    "dent_threshold": CONFIDENCE_THRESHOLDS[1],
    "images_processed": processed_images,
    "TP": total_tp,
    "FP": total_fp,
    "FN": total_fn,
    "precision": overall_precision,
    "recall": overall_recall,
    "F1": overall_f1,
}])

detection_df = pd.DataFrame(
    detection_records
)

image_df = pd.DataFrame(
    image_records
)

class_results_df.to_csv(
    OUTPUT_DIR / "per_class_test_metrics.csv",
    index=False
)

overall_results_df.to_csv(
    OUTPUT_DIR / "overall_test_metrics.csv",
    index=False
)

detection_df.to_csv(
    OUTPUT_DIR / "test_detections.csv",
    index=False
)

image_df.to_csv(
    OUTPUT_DIR / "per_image_test_metrics.csv",
    index=False
)

print("\n")
print("=" * 70)
print("REPORTS SAVED")
print("=" * 70)

print(OUTPUT_DIR)

print("\nFiles:")
print("1. per_class_test_metrics.csv")
print("2. overall_test_metrics.csv")
print("3. test_detections.csv")
print("4. per_image_test_metrics.csv")
print("5. annotated/ - annotated test images")

print("\nFinal test evaluation completed.")

# ============================================================
# STANDARD mAP EVALUATION ON TEST SET
# ============================================================

print("\n")
print("=" * 70)
print("STANDARD mAP TEST EVALUATION")
print("=" * 70)

map_results = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=IMAGE_SIZE,
    batch=16,
    conf=0.001,
    iou=0.7,
    device=DEVICE,
    workers=0,
    plots=True,
    project=str(OUTPUT_DIR),
    name="standard_map_evaluation",
    exist_ok=True
)

# ------------------------------------------------------------
# OVERALL mAP
# ------------------------------------------------------------

print("\nOVERALL TEST mAP RESULTS")

print(f"Precision : {map_results.box.mp:.4f}")
print(f"Recall    : {map_results.box.mr:.4f}")
print(f"mAP50     : {map_results.box.map50:.4f}")
print(f"mAP50-95  : {map_results.box.map:.4f}")

# ------------------------------------------------------------
# PER-CLASS mAP
# ------------------------------------------------------------

print("\nPER-CLASS mAP RESULTS")

map_class_results = []

for class_id, class_name in CLASS_NAMES.items():

    precision = map_results.box.p[class_id]
    recall = map_results.box.r[class_id]
    map50 = map_results.box.ap50[class_id]
    map50_95 = map_results.box.ap[class_id]

    print(f"\nClass: {class_name}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"mAP50     : {map50:.4f}")
    print(f"mAP50-95  : {map50_95:.4f}")

    map_class_results.append({
        "class": class_name,
        "precision": float(precision),
        "recall": float(recall),
        "mAP50": float(map50),
        "mAP50-95": float(map50_95),
    })

# ------------------------------------------------------------
# SAVE mAP REPORTS
# ------------------------------------------------------------

map_overall_df = pd.DataFrame([{
    "model": "YOLO26s",
    "experiment": "V4",
    "split": "test",
    "precision": float(map_results.box.mp),
    "recall": float(map_results.box.mr),
    "mAP50": float(map_results.box.map50),
    "mAP50-95": float(map_results.box.map),
}])

map_per_class_df = pd.DataFrame(
    map_class_results
)

map_overall_df.to_csv(
    OUTPUT_DIR / "standard_map_overall.csv",
    index=False
)

map_per_class_df.to_csv(
    OUTPUT_DIR / "standard_map_per_class.csv",
    index=False
)

print("\nStandard mAP reports saved.")

print("\n")
print("=" * 70)
print("ALL EVALUATIONS COMPLETED")
print("=" * 70)

print("Output directory:")
print(OUTPUT_DIR)