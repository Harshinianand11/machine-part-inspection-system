from pathlib import Path
from ultralytics import YOLO


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = ROOT / "data" / "yolo_dataset" / "data.yaml"
MODEL_NAME = "yolov8n.pt"
PROJECT_DIR = ROOT / "runs" / "detect"
EXPERIMENT_NAME = "scratch_dent_cpu_v1"

# ============================================================
# TRAINING CONFIGURATION
# ============================================================

EPOCHS = 80
IMAGE_SIZE = 416
BATCH_SIZE = 4
DEVICE = "cpu"
WORKERS = 0
SEED = 42


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train_model():

    # Verify dataset configuration exists
    if not DATA_YAML.exists():

        raise FileNotFoundError(
            f"Dataset configuration not found: {DATA_YAML}"
        )

    print("=" * 60)
    print("SCRATCH AND DENT DETECTION - YOLOv8n")
    print("=" * 60)

    print(f"Dataset       : {DATA_YAML}")
    print(f"Model         : {MODEL_NAME}")
    print(f"Device        : {DEVICE}")
    print(f"Epochs        : {EPOCHS}")
    print(f"Image size    : {IMAGE_SIZE}")
    print(f"Batch size    : {BATCH_SIZE}")

    # Load pretrained YOLOv8 nano model
    model = YOLO(MODEL_NAME)

    # ========================================================
    # TRAIN
    # ========================================================

    results = model.train(

        # Dataset
        data=str(DATA_YAML),

        # Training duration
        epochs=EPOCHS,
        patience=0,

        # Input configuration
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        # CPU configuration
        device=DEVICE,
        workers=WORKERS,

        # Reproducibility
        seed=SEED,
        deterministic=True,

        # Output configuration
        project=str(PROJECT_DIR),
        name=EXPERIMENT_NAME,
        exist_ok=True,

        # Checkpoint saving
        save=True,
        save_period=10,

        # No validation yet
        val=False,

        # Optimizer
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,

        # Learning rate scheduling
        cos_lr=True,
        warmup_epochs=3,

        # Data augmentation
        degrees=5.0,
        translate=0.05,
        scale=0.15,

        fliplr=0.5,
        flipud=0.0,

        hsv_h=0.015,
        hsv_s=0.3,
        hsv_v=0.2,

        mosaic=0.1,
        close_mosaic=10,

        # Resource management
        cache=False,
        amp=False,

        # Logging
        plots=True,
        verbose=True,
    )

    # ========================================================
    # TRAINING COMPLETED
    # ========================================================

    run_dir = PROJECT_DIR / EXPERIMENT_NAME

    weights_dir = run_dir / "weights"

    last_weights = weights_dir / "last.pt"

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Training results : {run_dir}")

    print(f"Last checkpoint : {last_weights}")

    if last_weights.exists():

        print("\nCheckpoint successfully saved.")

    else:

        print("\nWARNING: last.pt was not found.")

    print("\nGenerated files may include:")

    print("  - weights/last.pt")
    print("  - weights/epoch*.pt")
    print("  - results.csv")
    print("  - results.png")
    print("  - train_batch*.jpg")

    print("\nTraining finished successfully.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    train_model()
