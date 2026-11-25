"""
Baseline validation for Machine Part Inspection YOLOv8 model.

Evaluates a trained model on a separate validation dataset.

Metrics:
    - Precision
    - Recall
    - mAP@50
    - mAP@50-95
    - Per-class metrics

Outputs:
    - Confusion matrix
    - PR curve
    - F1 curve
    - Precision curve
    - Recall curve
    - Metrics CSV
    - Metrics JSON

Run from project root:
    python src/evaluation/validate_model.py
"""

from pathlib import Path
import json
import sys

from ultralytics import YOLO


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Model
MODEL_PATH = PROJECT_ROOT / "models" / "best-fine-tuned.pt"

# Dataset
DATASET_ROOT = PROJECT_ROOT / "data" / "patch_dataset"

VAL_IMAGES = DATASET_ROOT / "images" / "val"
VAL_LABELS = DATASET_ROOT / "labels" / "val"

# Evaluation settings
IMAGE_SIZE = 640
BATCH_SIZE = 8

# CPU inference for local evaluation
DEVICE = "cpu"

# Evaluation thresholds
CONF_THRESHOLD = 0.001
NMS_IOU_THRESHOLD = 0.7

# Class names
CLASS_NAMES = {
    0: "scratch",
    1: "dent"
}

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "runs" / "evaluation"

RUN_NAME = "baseline_validation_640"


# ============================================================
# 2. VALIDATE PATHS
# ============================================================

print("=" * 60)
print("MACHINE PART INSPECTION - BASELINE VALIDATION")
print("=" * 60)

print("\nProject root:", PROJECT_ROOT)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"\nModel file not found:\n{MODEL_PATH}\n\n"
        "Place your trained best.pt inside the models directory."
    )

if not VAL_IMAGES.exists():
    raise FileNotFoundError(
        f"\nValidation images directory not found:\n{VAL_IMAGES}"
    )

if not VAL_LABELS.exists():
    raise FileNotFoundError(
        f"\nValidation labels directory not found:\n{VAL_LABELS}"
    )


# ============================================================
# 3. VERIFY VALIDATION DATASET
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}

val_images = sorted([
    file for file in VAL_IMAGES.iterdir()
    if file.suffix.lower() in IMAGE_EXTENSIONS
])

val_labels = sorted(VAL_LABELS.glob("*.txt"))

image_stems = {
    file.stem for file in val_images
}

label_stems = {
    file.stem for file in val_labels
}

missing_labels = image_stems - label_stems
orphan_labels = label_stems - image_stems

print("\n========== DATASET VERIFICATION ==========")

print(f"Validation images : {len(val_images)}")
print(f"Validation labels : {len(val_labels)}")
print(f"Missing labels    : {len(missing_labels)}")
print(f"Orphan labels     : {len(orphan_labels)}")

if missing_labels:
    print("\nImages missing labels:")
    for filename in list(missing_labels)[:10]:
        print(filename)

if orphan_labels:
    print("\nLabels without images:")
    for filename in list(orphan_labels)[:10]:
        print(filename)

if not val_images:
    raise RuntimeError("No validation images found.")

if missing_labels or orphan_labels:
    raise RuntimeError(
        "Validation image-label mismatch. "
        "Fix the dataset before evaluation."
    )

print("\nDataset integrity verified.")


# ============================================================
# 4. GENERATE DATASET YAML
# ============================================================

DATA_YAML = DATASET_ROOT / "validation.yaml"

DATA_YAML.write_text(
    f"""
path: {DATASET_ROOT.as_posix()}

train: images/train
val: images/val

names:
  0: scratch
  1: dent
""".strip(),
    encoding="utf-8"
)

print("\nDataset configuration:")
print(DATA_YAML.read_text())


# ============================================================
# 5. LOAD MODEL
# ============================================================

print("\n========== LOADING MODEL ==========")

print("Model:", MODEL_PATH)

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")

print("Classes:", model.names)


# ============================================================
# 6. RUN VALIDATION
# ============================================================

print("\n========== RUNNING VALIDATION ==========")

print(f"Image size       : {IMAGE_SIZE}")
print(f"Batch size       : {BATCH_SIZE}")
print(f"Device           : {DEVICE}")
print(f"Confidence       : {CONF_THRESHOLD}")
print(f"NMS IoU          : {NMS_IOU_THRESHOLD}")

metrics = model.val(
    data=str(DATA_YAML),

    split="val",

    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    device=DEVICE,

    conf=CONF_THRESHOLD,
    iou=NMS_IOU_THRESHOLD,

    workers=0,

    plots=True,
    verbose=True,

    project=str(OUTPUT_DIR),
    name=RUN_NAME,
    exist_ok=True
)


# ============================================================
# 7. EXTRACT OVERALL METRICS
# ============================================================

overall_metrics = {
    "precision": float(metrics.box.mp),
    "recall": float(metrics.box.mr),
    "mAP50": float(metrics.box.map50),
    "mAP50-95": float(metrics.box.map)
}


# ============================================================
# 8. EXTRACT PER-CLASS METRICS
# ============================================================

per_class_metrics = {}

for class_id, class_name in CLASS_NAMES.items():

    if class_id >= len(metrics.box.p):
        continue

    per_class_metrics[class_name] = {
        "precision": float(metrics.box.p[class_id]),
        "recall": float(metrics.box.r[class_id]),
        "mAP50": float(metrics.box.ap50[class_id]),
        "mAP50-95": float(metrics.box.ap[class_id])
    }


# ============================================================
# 9. PRINT RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("BASELINE VALIDATION RESULTS")
print("=" * 60)

print("\nOVERALL METRICS")
print("-" * 40)

print(
    f"Precision     : "
    f"{overall_metrics['precision']:.4f}"
)

print(
    f"Recall        : "
    f"{overall_metrics['recall']:.4f}"
)

print(
    f"mAP@50        : "
    f"{overall_metrics['mAP50']:.4f}"
)

print(
    f"mAP@50-95     : "
    f"{overall_metrics['mAP50-95']:.4f}"
)


print("\nPER-CLASS METRICS")
print("-" * 40)

for class_name, class_metrics in per_class_metrics.items():

    print(f"\nClass: {class_name}")

    print(
        f"Precision     : "
        f"{class_metrics['precision']:.4f}"
    )

    print(
        f"Recall        : "
        f"{class_metrics['recall']:.4f}"
    )

    print(
        f"mAP@50        : "
        f"{class_metrics['mAP50']:.4f}"
    )

    print(
        f"mAP@50-95     : "
        f"{class_metrics['mAP50-95']:.4f}"
    )


# ============================================================
# 10. SAVE METRICS TO JSON
# ============================================================

evaluation_summary = {
    "model": str(MODEL_PATH),
    "dataset": str(DATASET_ROOT),
    "evaluation_parameters": {
        "imgsz": IMAGE_SIZE,
        "batch": BATCH_SIZE,
        "device": DEVICE,
        "confidence_threshold": CONF_THRESHOLD,
        "nms_iou_threshold": NMS_IOU_THRESHOLD
    },
    "overall_metrics": overall_metrics,
    "per_class_metrics": per_class_metrics
}

save_directory = OUTPUT_DIR / RUN_NAME

save_directory.mkdir(
    parents=True,
    exist_ok=True
)

json_path = save_directory / "metrics.json"

with open(json_path, "w", encoding="utf-8") as file:

    json.dump(
        evaluation_summary,
        file,
        indent=4
    )


# ============================================================
# 11. SAVE METRICS TO CSV
# ============================================================

import pandas as pd

rows = []

# Overall metrics
rows.append({
    "class": "overall",
    **overall_metrics
})

# Per-class metrics
for class_name, class_metrics in per_class_metrics.items():

    rows.append({
        "class": class_name,
        **class_metrics
    })

metrics_df = pd.DataFrame(rows)

csv_path = save_directory / "metrics.csv"

metrics_df.to_csv(
    csv_path,
    index=False
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("VALIDATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nMetrics saved:")
print(json_path)
print(csv_path)

print("\nPlots and artifacts saved inside:")
print(save_directory)

print("\nFinal metrics table:")
print(metrics_df.round(4).to_string(index=False))

print("\n" + "=" * 60)