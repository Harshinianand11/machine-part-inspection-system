from pathlib import Path
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT
    / "runs"
    / "detect"
    / "scratch_dent_640_v2"
    / "weights"
    / "best.pt"
)

IMAGE_DIR = (
    ROOT
    / "data"
    / "yolo_dataset"
    / "images"
    / "val"
)

OUTPUT_DIR = ROOT / "runs" / "predictions" / "v2_validation"


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    model = YOLO(str(MODEL_PATH))

    print("Running validation predictions...")
    print(f"Model: {MODEL_PATH}")

    results = model.predict(

        source=str(IMAGE_DIR),

        imgsz=640,

        # Low threshold to visualize weak predictions
        conf=0.01,

        # NMS threshold
        iou=0.45,

        device="cpu",

        save=True,
        save_txt=True,
        save_conf=True,

        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,

        exist_ok=True,

        verbose=True,
    )

    print("\nPrediction completed.")

    print(f"Output directory: {OUTPUT_DIR}")

    total_detections = 0

    for result in results:

        detection_count = len(result.boxes)

        total_detections += detection_count

        print(
            f"{Path(result.path).name}: "
            f"{detection_count} detections"
        )

    print(f"\nTotal detections: {total_detections}")


if __name__ == "__main__":
    main()
