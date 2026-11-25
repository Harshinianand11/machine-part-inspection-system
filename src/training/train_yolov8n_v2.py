from pathlib import Path
from ultralytics import YOLO

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = ROOT / "data" / "yolo_dataset" / "data.yaml"
MODEL_NAME = "yolov8n.pt"
PROJECT_DIR = ROOT / "runs" / "detect"
EXPERIMENT_NAME = "scratch_dent_640_v2"


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 2
DEVICE = "cpu"
WORKERS = 0
SEED = 42

# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_model():

    if not DATA_YAML.exists():

        raise FileNotFoundError(
            f"Dataset YAML not found: {DATA_YAML}"
        )

    print("=" * 60)
    print("SCRATCH & DENT DETECTION - EXPERIMENT V2")
    print("=" * 60)

    print(f"Model         : {MODEL_NAME}")
    print(f"Dataset       : {DATA_YAML}")
    print(f"Image size    : {IMAGE_SIZE}")
    print(f"Batch size    : {BATCH_SIZE}")
    print(f"Epochs        : {EPOCHS}")
    print(f"Device        : {DEVICE}")
    print("Validation    : Enabled")
    print("Mosaic        : Disabled")

    # Load pretrained weights
    model = YOLO(MODEL_NAME)

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    results = model.train(

        # Dataset
        data=str(DATA_YAML),

        # Training
        epochs=EPOCHS,
        patience=25,

        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        device=DEVICE,
        workers=WORKERS,

        # Reproducibility
        seed=SEED,
        deterministic=True,

        # Output
        project=str(PROJECT_DIR),
        name=EXPERIMENT_NAME,
        exist_ok=False,

        # Checkpoints
        save=True,
        save_period=10,

        # Validation
        val=True,
        plots=True,

        # Optimizer
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,

        # Learning rate scheduling
        cos_lr=True,
        warmup_epochs=3,

        # Augmentation
        degrees=5.0,
        translate=0.05,
        scale=0.15,

        fliplr=0.5,
        flipud=0.0,

        hsv_h=0.015,
        hsv_s=0.3,
        hsv_v=0.2,

        # Disable mosaic for tiny defects
        mosaic=0.0,
        close_mosaic=0,

        # Resources
        cache=False,
        amp=False,

        verbose=True,
    )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    run_dir = PROJECT_DIR / EXPERIMENT_NAME

    weights_dir = run_dir / "weights"

    best_weights = weights_dir / "best.pt"
    last_weights = weights_dir / "last.pt"

    print("\n" + "=" * 60)
    print("EXPERIMENT V2 COMPLETED")
    print("=" * 60)

    print(f"Run directory : {run_dir}")

    print(f"Best model   : {best_weights}")
    print(f"Last model   : {last_weights}")

    if best_weights.exists():

        print("\nBest checkpoint successfully saved.")

    else:

        print("\nWARNING: best.pt was not found.")

    if last_weights.exists():

        print("Last checkpoint successfully saved.")

    print("\nTraining and validation completed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    train_model()
