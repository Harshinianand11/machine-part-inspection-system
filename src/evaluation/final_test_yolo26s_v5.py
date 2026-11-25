from pathlib import Path
import csv

import numpy as np
import yaml
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "models" / "best-yolo26s-v5.pt"
)

DATA_YAML = ROOT / "data" / "patch_dataset" / "data.yaml"

THRESHOLD_CSV = (
    ROOT / "evaluation_results" / "v5" / "best_thresholds.csv"
)

OUTPUT_DIR = ROOT / "evaluation_results" / "v5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 640
BATCH_SIZE = 16
DEVICE = "cpu"
WORKERS = 4

INFERENCE_CONFIDENCE = 0.001
NMS_IOU = 0.45
MATCH_IOU = 0.50

CLASS_NAMES = {
    0: "scratch",
    1: "dent",
}


# ============================================================
# DATASET PATH RESOLUTION
# ============================================================

def resolve_dataset_paths(data_yaml, split="test"):

    with open(data_yaml, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dataset_root = Path(config.get("path", data_yaml.parent))

    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()

    split_path = Path(config[split])

    if not split_path.is_absolute():
        split_path = (dataset_root / split_path).resolve()

    parts = list(split_path.parts)

    if "images" not in parts:
        raise ValueError(
            f"Could not identify 'images' in dataset path: {split_path}"
        )

    images_index = len(parts) - 1 - parts[::-1].index("images")

    label_parts = parts.copy()
    label_parts[images_index] = "labels"

    label_dir = Path(*label_parts)

    if not split_path.exists():
        raise FileNotFoundError(
            f"Image directory does not exist: {split_path}"
        )

    if not label_dir.exists():
        raise FileNotFoundError(
            f"Label directory does not exist: {label_dir}"
        )

    return split_path, label_dir


# ============================================================
# LABEL AND BOX UTILITIES
# ============================================================

def load_yolo_labels(label_path):

    if not label_path.exists():
        return np.empty((0, 5), dtype=np.float32)

    if label_path.stat().st_size == 0:
        return np.empty((0, 5), dtype=np.float32)

    labels = np.loadtxt(label_path, dtype=np.float32)

    if labels.ndim == 1:
        labels = labels.reshape(1, -1)

    if labels.shape[1] != 5:
        raise ValueError(
            f"Invalid YOLO label format in {label_path}"
        )

    return labels


def xywh_normalized_to_xyxy_pixels(
    boxes,
    image_width,
    image_height
):

    if len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float32)

    boxes = boxes.copy()

    x_center = boxes[:, 0] * image_width
    y_center = boxes[:, 1] * image_height
    width = boxes[:, 2] * image_width
    height = boxes[:, 3] * image_height

    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2

    return np.column_stack(
        (x1, y1, x2, y2)
    ).astype(np.float32)


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)

    intersection = intersection_width * intersection_height

    area1 = max(0.0, box1[2] - box1[0]) * max(
        0.0, box1[3] - box1[1]
    )

    area2 = max(0.0, box2[2] - box2[0]) * max(
        0.0, box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# LOAD VALIDATION-SELECTED THRESHOLDS
# ============================================================

def load_best_thresholds(csv_path):

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Threshold CSV not found: {csv_path}\n"
            "Run tune_thresholds_v5.py first."
        )

    thresholds = {}

    with open(csv_path, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            class_id = int(row["class_id"])
            threshold = float(row["threshold"])

            thresholds[class_id] = threshold

    for class_id in CLASS_NAMES:

        if class_id not in thresholds:
            raise ValueError(
                f"Threshold missing for class {CLASS_NAMES[class_id]}"
            )

    return thresholds


# ============================================================
# CUSTOM TEST METRICS
# ============================================================

def calculate_class_metrics(
    cached_results,
    class_id,
    confidence_threshold
):

    TP = 0
    FP = 0
    FN = 0

    for item in cached_results:

        gt_boxes = item["gt_boxes"]
        gt_classes = item["gt_classes"]

        pred_boxes = item["pred_boxes"]
        pred_classes = item["pred_classes"]
        pred_confidences = item["pred_confidences"]

        class_gt_indices = np.where(
            gt_classes == class_id
        )[0]

        class_gt_boxes = gt_boxes[class_gt_indices]

        class_pred_indices = np.where(
            (pred_classes == class_id)
            & (pred_confidences >= confidence_threshold)
        )[0]

        class_pred_indices = sorted(
            class_pred_indices,
            key=lambda index: pred_confidences[index],
            reverse=True
        )

        matched_gt = set()

        for pred_index in class_pred_indices:

            pred_box = pred_boxes[pred_index]

            best_iou = 0.0
            best_gt_index = None

            for gt_index, gt_box in enumerate(class_gt_boxes):

                if gt_index in matched_gt:
                    continue

                iou = calculate_iou(pred_box, gt_box)

                if iou > best_iou:
                    best_iou = iou
                    best_gt_index = gt_index

            if best_gt_index is not None and best_iou >= MATCH_IOU:

                TP += 1
                matched_gt.add(best_gt_index)

            else:
                FP += 1

        FN += len(class_gt_boxes) - len(matched_gt)

    precision = TP / (TP + FP) if TP + FP > 0 else 0.0
    recall = TP / (TP + FN) if TP + FN > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "threshold": confidence_threshold,
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    thresholds = load_best_thresholds(THRESHOLD_CSV)

    print("=" * 65)
    print("V5 FINAL TEST EVALUATION")
    print("=" * 65)

    print(f"\nModel: {MODEL_PATH}")

    print("\nValidation-selected confidence thresholds:")

    for class_id, class_name in CLASS_NAMES.items():
        print(
            f"{class_name}: {thresholds[class_id]:.2f}"
        )

    image_dir, label_dir = resolve_dataset_paths(
        DATA_YAML,
        split="test"
    )

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }

    image_paths = sorted(
        path for path in image_dir.rglob("*")
        if path.suffix.lower() in image_extensions
    )

    if not image_paths:
        raise RuntimeError(
            f"No test images found in {image_dir}"
        )

    print(f"\nTest images: {len(image_paths)}")
    print(f"Image directory: {image_dir}")

    model = YOLO(str(MODEL_PATH))

    cached_results = []

    # --------------------------------------------------------
    # Test inference
    # --------------------------------------------------------

    print("\nRunning test inference...")

    for index, image_path in enumerate(image_paths, start=1):

        relative_path = image_path.relative_to(image_dir)

        label_path = (
            label_dir / relative_path.with_suffix(".txt")
        )

        results = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=INFERENCE_CONFIDENCE,
            iou=NMS_IOU,
            device=DEVICE,
            verbose=False
        )

        result = results[0]

        image_height, image_width = result.orig_shape

        labels = load_yolo_labels(label_path)

        gt_boxes = xywh_normalized_to_xyxy_pixels(
            labels[:, 1:5],
            image_width=image_width,
            image_height=image_height
        )

        gt_classes = (
            labels[:, 0].astype(int)
            if len(labels) > 0
            else np.empty((0,), dtype=int)
        )

        if result.boxes is not None and len(result.boxes) > 0:

            pred_boxes = (
                result.boxes.xyxy.cpu().numpy()
            )

            pred_confidences = (
                result.boxes.conf.cpu().numpy()
            )

            pred_classes = (
                result.boxes.cls.cpu().numpy().astype(int)
            )

        else:

            pred_boxes = np.empty((0, 4), dtype=np.float32)
            pred_confidences = np.empty((0,), dtype=np.float32)
            pred_classes = np.empty((0,), dtype=int)

        # Coordinate sanity check
        if index == 1:

            print("\n========== COORDINATE SANITY CHECK ==========")
            print(f"Image: {image_path.name}")
            print(f"Image shape: {result.orig_shape}")

            print("\nGround-truth boxes (pixel XYXY):")
            print(
                gt_boxes[:3]
                if len(gt_boxes) > 0
                else "No ground-truth boxes."
            )

            print("\nPredicted boxes (pixel XYXY):")
            print(
                pred_boxes[:3]
                if len(pred_boxes) > 0
                else "No predictions."
            )

            print("=============================================\n")

            if len(gt_boxes) > 0:
                assert np.max(gt_boxes) > 1.0, (
                    "Ground-truth boxes still appear normalized."
                )

            if len(pred_boxes) > 0:
                assert np.max(pred_boxes) > 1.0, (
                    "Predicted boxes unexpectedly appear normalized."
                )

        cached_results.append({
            "gt_boxes": gt_boxes,
            "gt_classes": gt_classes,
            "pred_boxes": pred_boxes,
            "pred_classes": pred_classes,
            "pred_confidences": pred_confidences,
        })

        if index % 100 == 0 or index == len(image_paths):
            print(
                f"Processed {index}/{len(image_paths)} test images"
            )

    # --------------------------------------------------------
    # Custom operating-point metrics
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("CUSTOM TEST RESULTS")
    print("=" * 65)

    test_rows = []

    total_TP = 0
    total_FP = 0
    total_FN = 0

    for class_id, class_name in CLASS_NAMES.items():

        metrics = calculate_class_metrics(
            cached_results,
            class_id,
            thresholds[class_id]
        )

        test_rows.append(metrics)

        total_TP += metrics["TP"]
        total_FP += metrics["FP"]
        total_FN += metrics["FN"]

        print(f"\nClass: {class_name}")
        print(f"Threshold : {metrics['threshold']:.2f}")
        print(f"TP        : {metrics['TP']}")
        print(f"FP        : {metrics['FP']}")
        print(f"FN        : {metrics['FN']}")
        print(f"Precision : {metrics['precision']:.4f}")
        print(f"Recall    : {metrics['recall']:.4f}")
        print(f"F1        : {metrics['f1']:.4f}")

    overall_precision = (
        total_TP / (total_TP + total_FP)
        if total_TP + total_FP > 0
        else 0.0
    )

    overall_recall = (
        total_TP / (total_TP + total_FN)
        if total_TP + total_FN > 0
        else 0.0
    )

    overall_f1 = (
        2 * overall_precision * overall_recall
        / (overall_precision + overall_recall)
        if overall_precision + overall_recall > 0
        else 0.0
    )

    print("\n" + "=" * 65)
    print("OVERALL TEST RESULTS")
    print("=" * 65)

    print(f"TP        : {total_TP}")
    print(f"FP        : {total_FP}")
    print(f"FN        : {total_FN}")
    print(f"Precision : {overall_precision:.4f}")
    print(f"Recall    : {overall_recall:.4f}")
    print(f"F1        : {overall_f1:.4f}")

    # Save custom metrics
    custom_csv = OUTPUT_DIR / "custom_test_metrics_v5.csv"

    fieldnames = [
        "class_id",
        "class_name",
        "threshold",
        "TP",
        "FP",
        "FN",
        "precision",
        "recall",
        "f1",
    ]

    with open(custom_csv, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(test_rows)

        writer.writerow({
            "class_id": "overall",
            "class_name": "overall",
            "threshold": "",
            "TP": total_TP,
            "FP": total_FP,
            "FN": total_FN,
            "precision": overall_precision,
            "recall": overall_recall,
            "f1": overall_f1,
        })

    print(f"\nCustom metrics saved: {custom_csv}")

    # --------------------------------------------------------
    # Standard Ultralytics test mAP
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STANDARD ULTRALYTICS TEST METRICS")
    print("=" * 65)

    print(
        "\nRunning standard test evaluation. "
        "This uses Ultralytics' built-in matching and metric calculation."
    )

    standard_results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        conf=0.001,
        iou=0.7,
        device=DEVICE,
        workers=WORKERS,
        plots=True,
        project=str(OUTPUT_DIR),
        name="v5_standard_test",
        exist_ok=True
    )

    print("\nStandard test metrics:")

    for metric_name, metric_value in standard_results.results_dict.items():
        print(f"{metric_name}: {metric_value}")

    print("\n" + "=" * 65)
    print("V5 FINAL TEST EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()