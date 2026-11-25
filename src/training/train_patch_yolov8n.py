from pathlib import Path
from ultralytics import YOLO

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = ROOT / "data" / "patch_dataset" / "data.yaml"
PROJECT_DIR = ROOT / "runs" / "detect"
RUN_NAME = "scratch_dent_patch_v3_fast"

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "yolov8n.pt"
EPOCHS = 35
IMAGE_SIZE = 416
BATCH_SIZE = 4
DEVICE = "cpu"
WORKERS = 0

# ============================================================
# TRAIN
# ============================================================

def train_model():

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {DATA_YAML}"
        )

    print("=" * 60)
    print("EXPERIMENT V3 - PATCH-BASED YOLO TRAINING")
    print("=" * 60)

    print(f"Dataset : {DATA_YAML}")
    print(f"Model   : {MODEL_NAME}")
    print(f"Device  : {DEVICE}")
    print(f"Epochs  : {EPOCHS}")
    print(f"Image   : {IMAGE_SIZE}")
    print(f"Batch   : {BATCH_SIZE}")

    model = YOLO(MODEL_NAME)

    results = model.train(
        # Dataset
        data=str(DATA_YAML),

        # Training
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,

        # Reproducibility
        seed=42,
        deterministic=True,

        # Validation
        val=True,
        patience=10,

        # Optimizer
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,

        # Conservative augmentation
        degrees=3.0,
        translate=0.05,
        scale=0.10,

        fliplr=0.5,
        flipud=0.5,

        hsv_h=0.01,
        hsv_s=0.20,
        hsv_v=0.15,

        # Patches are already crops; avoid mosaic
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,

        # Training output
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=True,

        save=True,
        save_period=10,

        plots=True,
        cache=False,
        amp=False,

        verbose=True
    )

    run_dir = PROJECT_DIR / RUN_NAME
    weights_dir = run_dir / "weights"

    best_checkpoint = weights_dir / "best.pt"
    last_checkpoint = weights_dir / "last.pt"

    print("\n" + "=" * 60)
    print("EXPERIMENT V3 COMPLETED")
    print("=" * 60)

    print(f"Run directory : {run_dir}")

    if best_checkpoint.exists():
        print(f"Best model   : {best_checkpoint}")

    if last_checkpoint.exists():
        print(f"Last model   : {last_checkpoint}")

    print("\nReview these files:")
    print("  results.csv")
    print("  results.png")
    print("  confusion_matrix.png")
    print("  confusion_matrix_normalized.png")
    print("  PR_curve.png")
    print("  F1_curve.png")
    print("  val_batch*_pred.jpg")
    print("  val_batch*_labels.jpg")


if __name__ == "__main__":
    train_model()
