
from pathlib import Path
from ultralytics import YOLO


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_YAML = ROOT / "data" / "yolo_dataset" / "data.yaml"

MODEL_PATH = (
    ROOT
    / "runs"
    / "detect"
    / "scratch_dent_cpu_v1"
    / "weights"
    / "last.pt"
)

PROJECT_DIR = ROOT / "runs" / "detect"

EXPERIMENT_NAME = "scratch_dent_validation_v1"


# ============================================================
# VALIDATION CONFIGURATION
# ============================================================

IMAGE_SIZE = 416
BATCH_SIZE = 4

DEVICE = "cpu"
WORKERS = 0

CONFIDENCE = 0.001
IOU_THRESHOLD = 0.6


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate_model():

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    if not DATA_YAML.exists():

        raise FileNotFoundError(
            f"Dataset YAML not found: {DATA_YAML}"
        )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PATH}"
        )

    validation_images = (
        ROOT / "data" / "yolo_dataset" / "images" / "val"
    )

    validation_labels = (
        ROOT / "data" / "yolo_dataset" / "labels" / "val"
    )

    if not validation_images.exists():

        raise FileNotFoundError(
            f"Validation image directory missing: "
            f"{validation_images}"
        )

    if not validation_labels.exists():

        raise FileNotFoundError(
            f"Validation label directory missing: "
            f"{validation_labels}"
        )

    # --------------------------------------------------------
    # Dataset sanity check
    # --------------------------------------------------------

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
    }

    images = [
        file
        for file in validation_images.iterdir()
        if file.suffix.lower() in image_extensions
    ]

    labels = list(validation_labels.glob("*.txt"))

    print("=" * 60)
    print("VALIDATION DATASET")
    print("=" * 60)

    print(f"Validation images : {len(images)}")
    print(f"Validation labels: {len(labels)}")

    if len(images) == 0:

        raise RuntimeError(
            "No validation images found."
        )

    if len(images) != len(labels):

        print(
            "\nWARNING: Image and label counts differ."
            "\nCheck for missing YOLO label files."
        )

    # --------------------------------------------------------
    # Load trained model
    # --------------------------------------------------------

    print("\nLoading trained model...")

    model = YOLO(str(MODEL_PATH))

    print(f"Model loaded: {MODEL_PATH}")

    # --------------------------------------------------------
    # Run validation
    # --------------------------------------------------------

    print("\nStarting validation...\n")

    results = model.val(

        data=str(DATA_YAML),

        split="val",

        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        device=DEVICE,
        workers=WORKERS,

        # Low confidence threshold allows the evaluator
        # to construct a precision-recall curve.
        conf=CONFIDENCE,

        iou=IOU_THRESHOLD,

        # Output
        project=str(PROJECT_DIR),
        name=EXPERIMENT_NAME,
        exist_ok=True,

        plots=True,
        verbose=True,

    )

    # --------------------------------------------------------
    # Print evaluation metrics
    # --------------------------------------------------------

    metrics = results.box

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    print(f"Precision      : {metrics.mp:.4f}")
    print(f"Recall         : {metrics.mr:.4f}")
    print(f"mAP@50         : {metrics.map50:.4f}")
    print(f"mAP@50-95      : {metrics.map:.4f}")

    print("\nPer-class mAP@50-95:")

    for class_id, class_name in results.names.items():

        if class_id < len(metrics.maps):

            class_map = metrics.maps[class_id]

            print(
                f"{class_name:<15}: {class_map:.4f}"
            )

    # --------------------------------------------------------
    # Output location
    # --------------------------------------------------------

    output_dir = PROJECT_DIR / EXPERIMENT_NAME

    print("\n" + "=" * 60)
    print("VALIDATION COMPLETED")
    print("=" * 60)

    print(f"Results directory: {output_dir}")

    print("\nCheck the generated files for:")

    print("  - confusion_matrix.png")
    print("  - confusion_matrix_normalized.png")
    print("  - PR_curve.png")
    print("  - F1_curve.png")
    print("  - P_curve.png")
    print("  - R_curve.png")
    print("  - val_batch*_pred.jpg")
    print("  - val_batch*_labels.jpg")

    print("\nValidation finished successfully.")

    return results


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    validate_model()
