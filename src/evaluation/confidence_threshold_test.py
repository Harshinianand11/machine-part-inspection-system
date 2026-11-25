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

OUTPUT_DIR = ROOT / "runs" / "confidence_test"

CONFIDENCE_THRESHOLDS = [0.25, 0.50, 0.75]


def main():

    model = YOLO(str(MODEL_PATH))

    for threshold in CONFIDENCE_THRESHOLDS:

        print("\n" + "=" * 50)
        print(f"CONFIDENCE THRESHOLD: {threshold}")
        print("=" * 50)

        results = model.predict(
            source=str(IMAGE_DIR),

            imgsz=640,

            conf=threshold,
            iou=0.45,

            max_det=100,

            device="cpu",

            save=True,

            project=str(OUTPUT_DIR),
            name=f"conf_{threshold}",

            exist_ok=True,

            verbose=False,
        )

        total_detections = 0

        for result in results:

            count = len(result.boxes)

            total_detections += count

            print(
                f"{Path(result.path).name}: "
                f"{count} detections"
            )

        print(
            f"\nTotal detections at "
            f"confidence {threshold}: "
            f"{total_detections}"
        )

        print(
            f"Average detections per image: "
            f"{total_detections / len(results):.2f}"
        )


if __name__ == "__main__":
    main()
