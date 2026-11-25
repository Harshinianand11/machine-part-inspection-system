from pathlib import Path
import csv
import cv2
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

# Fine-tuned model
MODEL_PATH = (
    ROOT
    / "models"
    / "best-yolo26s.pt"
)

DATA_YAML = ROOT / "data" / "patch_dataset" / "data.yaml"

IMAGE_DIR = (
    ROOT
    / "data"
    / "patch_dataset"
    / "images"
    / "test"
)

LABEL_DIR = (
    ROOT
    / "data"
    / "patch_dataset"
    / "labels"
    / "test"
)

OUTPUT_DIR = (
    ROOT
    / "runs"
    / "evaluation"
    / "final_test_hard_negative_class_thresholds"
)

IMAGE_SIZE = 640

# ------------------------------------------------------------
# CLASS-SPECIFIC CONFIDENCE THRESHOLDS
# ------------------------------------------------------------

CONFIDENCE_THRESHOLDS = {
    0: 0.32,  # scratch
    1: 0.51,  # dent
}

# NMS IoU threshold
NMS_IOU = 0.45

# Matching IoU threshold
MATCH_IOU = 0.50

# Lowest threshold required for inference
MIN_CONFIDENCE = min(
    CONFIDENCE_THRESHOLDS.values()
)


# ============================================================
# GROUND TRUTH LOADING
# ============================================================

def load_ground_truth(label_path, image_width, image_height):

    ground_truth = []

    if not label_path.exists():
        return ground_truth

    with open(label_path, "r", encoding="utf-8") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) != 5:
                continue

            class_id = int(parts[0])

            x_center = float(parts[1]) * image_width
            y_center = float(parts[2]) * image_height

            box_width = float(parts[3]) * image_width
            box_height = float(parts[4]) * image_height

            x1 = x_center - box_width / 2
            y1 = y_center - box_height / 2

            x2 = x_center + box_width / 2
            y2 = y_center + box_height / 2

            ground_truth.append({
                "class_id": class_id,
                "box": [x1, y1, x2, y2],
                "matched": False
            })

    return ground_truth


# ============================================================
# IOU
# ============================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = (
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

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# MATCHING
# ============================================================

def match_predictions(
    predictions,
    ground_truth,
    class_id
):

    class_predictions = [
        p for p in predictions
        if p["class_id"] == class_id
    ]

    class_ground_truth = [
        gt for gt in ground_truth
        if gt["class_id"] == class_id
    ]

    # Match highest-confidence detections first
    class_predictions.sort(
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched_gt_indices = set()

    tp = 0
    fp = 0

    for prediction in class_predictions:

        best_iou = 0.0
        best_gt_index = None

        for gt_index, gt in enumerate(class_ground_truth):

            if gt_index in matched_gt_indices:
                continue

            iou = calculate_iou(
                prediction["box"],
                gt["box"]
            )

            if iou > best_iou:

                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is not None
            and best_iou >= MATCH_IOU
        ):

            matched_gt_indices.add(best_gt_index)

            class_ground_truth[
                best_gt_index
            ]["matched"] = True

            prediction["status"] = "TP"
            prediction["matched_iou"] = best_iou

            tp += 1

        else:

            prediction["status"] = "FP"
            prediction["matched_iou"] = best_iou

            fp += 1

    fn = len(class_ground_truth) - len(matched_gt_indices)

    return tp, fp, fn


# ============================================================
# METRICS
# ============================================================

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
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return precision, recall, f1


# ============================================================
# DRAW RESULTS
# ============================================================

def draw_predictions(
    image,
    predictions,
    ground_truth,
    class_names
):

    output = image.copy()

    # --------------------------------------------------------
    # Draw predicted boxes
    # --------------------------------------------------------

    for prediction in predictions:

        x1, y1, x2, y2 = map(
            int,
            prediction["box"]
        )

        class_name = class_names[
            prediction["class_id"]
        ]

        confidence = prediction["confidence"]

        status = prediction["status"]

        if status == "TP":

            color = (0, 255, 0)  # Green

        else:

            color = (0, 0, 255)  # Red

        label = (
            f"{class_name} "
            f"{confidence:.2f} "
            f"{status}"
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

    # --------------------------------------------------------
    # Draw missed GT boxes
    # --------------------------------------------------------

    for gt in ground_truth:

        if gt["matched"]:
            continue

        x1, y1, x2, y2 = map(
            int,
            gt["box"]
        )

        class_name = class_names[
            gt["class_id"]
        ]

        color = (0, 255, 255)  # Yellow

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            output,
            f"MISSED {class_name}",
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

    return output


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Validate paths
    # --------------------------------------------------------

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Test images not found: {IMAGE_DIR}"
        )

    if not LABEL_DIR.exists():
        raise FileNotFoundError(
            f"Test labels not found: {LABEL_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ANNOTATED_DIR = (
        OUTPUT_DIR / "annotated"
    )

    ANNOTATED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Get test images
    # --------------------------------------------------------

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp"
    }

    image_paths = sorted(
        [
            p for p in IMAGE_DIR.rglob("*")
            if p.suffix.lower() in image_extensions
        ]
    )

    if not image_paths:

        raise RuntimeError(
            "No test images found."
        )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = YOLO(str(MODEL_PATH))

    class_names = model.names

    print("=" * 70)
    print("FINAL TEST EVALUATION")
    print("HARD-NEGATIVE FINE-TUNED MODEL")
    print("CLASS-SPECIFIC CONFIDENCE THRESHOLDS")
    print("=" * 70)

    print(f"Model       : {MODEL_PATH}")
    print(f"Test images : {len(image_paths)}")
    print(f"Image size  : {IMAGE_SIZE}")
    print(f"NMS IoU     : {NMS_IOU}")
    print(f"Match IoU   : {MATCH_IOU}")

    print("\nConfidence thresholds:")

    for class_id, threshold in CONFIDENCE_THRESHOLDS.items():

        print(
            f"{class_names[class_id]:<15}: "
            f"{threshold:.2f}"
        )

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    class_stats = {
        class_id: {
            "tp": 0,
            "fp": 0,
            "fn": 0
        }
        for class_id in CONFIDENCE_THRESHOLDS
    }

    all_detection_rows = []

    processed_images = 0

    # --------------------------------------------------------
    # TEST INFERENCE
    # --------------------------------------------------------

    for index, image_path in enumerate(image_paths, start=1):

        image = cv2.imread(
            str(image_path)
        )

        if image is None:

            print(
                f"WARNING: Unable to read "
                f"{image_path.name}"
            )

            continue

        height, width = image.shape[:2]

        label_path = (
            LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        ground_truth = load_ground_truth(
            label_path,
            width,
            height
        )

        # ----------------------------------------------------
        # Run YOLO inference
        # ----------------------------------------------------

        result = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=MIN_CONFIDENCE,
            iou=NMS_IOU,
            device="cpu",
            verbose=False
        )[0]

        predictions = []

        # ----------------------------------------------------
        # Extract and filter predictions
        # ----------------------------------------------------

        if result.boxes is not None:

            for detection in result.boxes:

                class_id = int(
                    detection.cls[0].item()
                )

                confidence = float(
                    detection.conf[0].item()
                )

                if class_id not in CONFIDENCE_THRESHOLDS:
                    continue

                # Apply class-specific threshold
                threshold = CONFIDENCE_THRESHOLDS[
                    class_id
                ]

                if confidence < threshold:
                    continue

                box = (
                    detection.xyxy[0]
                    .cpu()
                    .numpy()
                    .tolist()
                )

                predictions.append({
                    "class_id": class_id,
                    "confidence": confidence,
                    "box": box,
                    "status": "",
                    "matched_iou": 0.0
                })

        # ----------------------------------------------------
        # Match predictions to ground truth
        # ----------------------------------------------------

        for class_id in CONFIDENCE_THRESHOLDS:

            tp, fp, fn = match_predictions(
                predictions,
                ground_truth,
                class_id
            )

            class_stats[class_id]["tp"] += tp
            class_stats[class_id]["fp"] += fp
            class_stats[class_id]["fn"] += fn

        # ----------------------------------------------------
        # Save individual detections
        # ----------------------------------------------------

        for prediction in predictions:

            all_detection_rows.append([
                image_path.name,
                class_names[prediction["class_id"]],
                prediction["confidence"],
                CONFIDENCE_THRESHOLDS[
                    prediction["class_id"]
                ],
                prediction["status"],
                prediction["matched_iou"],
                *prediction["box"]
            ])

        # ----------------------------------------------------
        # Save annotated image
        # ----------------------------------------------------

        annotated_image = draw_predictions(
            image,
            predictions,
            ground_truth,
            class_names
        )

        cv2.imwrite(
            str(ANNOTATED_DIR / image_path.name),
            annotated_image
        )

        processed_images += 1

        print(
            f"[{index}/{len(image_paths)}] "
            f"{image_path.name} | "
            f"Predictions: {len(predictions)}"
        )

    # ========================================================
    # PER-CLASS RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("PER-CLASS TEST RESULTS")
    print("=" * 70)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    summary_rows = []

    for class_id, stats in class_stats.items():

        tp = stats["tp"]
        fp = stats["fp"]
        fn = stats["fn"]

        precision, recall, f1 = calculate_metrics(
            tp,
            fp,
            fn
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        class_name = class_names[class_id]

        summary_rows.append([
            class_name,
            CONFIDENCE_THRESHOLDS[class_id],
            tp,
            fp,
            fn,
            precision,
            recall,
            f1
        ])

        print(f"\nClass: {class_name}")

        print(
            f"Threshold : "
            f"{CONFIDENCE_THRESHOLDS[class_id]:.2f}"
        )

        print(f"TP        : {tp}")
        print(f"FP        : {fp}")
        print(f"FN        : {fn}")

        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1        : {f1:.4f}")

    # ========================================================
    # OVERALL TEST RESULTS
    # ========================================================

    overall_precision, overall_recall, overall_f1 = (
        calculate_metrics(
            total_tp,
            total_fp,
            total_fn
        )
    )

    print("\n" + "=" * 70)
    print("OVERALL TEST RESULTS")
    print("=" * 70)

    print(f"Processed images : {processed_images}")

    print(f"TP               : {total_tp}")
    print(f"FP               : {total_fp}")
    print(f"FN               : {total_fn}")

    print(f"Precision        : {overall_precision:.4f}")
    print(f"Recall           : {overall_recall:.4f}")
    print(f"F1               : {overall_f1:.4f}")

    summary_rows.append([
        "overall",
        "class-specific",
        total_tp,
        total_fp,
        total_fn,
        overall_precision,
        overall_recall,
        overall_f1
    ])

    # ========================================================
    # SAVE SUMMARY CSV
    # ========================================================

    summary_csv = (
        OUTPUT_DIR / "test_summary.csv"
    )

    with open(
        summary_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "class",
            "threshold",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1"
        ])

        writer.writerows(summary_rows)

    # ========================================================
    # SAVE DETECTIONS CSV
    # ========================================================

    detections_csv = (
        OUTPUT_DIR / "test_detections.csv"
    )

    with open(
        detections_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image",
            "class",
            "confidence",
            "threshold",
            "status",
            "matched_iou",
            "x1",
            "y1",
            "x2",
            "y2"
        ])

        writer.writerows(
            all_detection_rows
        )

    # ========================================================
    # STANDARD mAP EVALUATION
    # ========================================================

    print("\n" + "=" * 70)
    print("STANDARD TEST mAP EVALUATION")
    print("=" * 70)

    map_metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMAGE_SIZE,
        conf=0.001,
        iou=0.7,
        device="cpu",
        workers=0,
        plots=True,
        verbose=True,
        project=str(OUTPUT_DIR),
        name="standard_map_evaluation",
        exist_ok=True
    )

    box = map_metrics.box

    print("\nSTANDARD mAP RESULTS")

    print(f"Precision : {box.mp:.4f}")
    print(f"Recall    : {box.mr:.4f}")
    print(f"mAP50     : {box.map50:.4f}")
    print(f"mAP50-95  : {box.map:.4f}")

    print("\nPER-CLASS mAP")

    for class_id, class_name in class_names.items():

        print(f"\nClass: {class_name}")

        print(f"Precision : {box.p[class_id]:.4f}")
        print(f"Recall    : {box.r[class_id]:.4f}")
        print(f"mAP50     : {box.ap50[class_id]:.4f}")
        print(f"mAP50-95  : {box.ap[class_id]:.4f}")

    # ========================================================
    # COMPLETION
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 70)

    print(f"\nClass-specific summary : {summary_csv}")
    print(f"Detection details     : {detections_csv}")
    print(f"Annotated images      : {ANNOTATED_DIR}")
    print(f"mAP results           : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
