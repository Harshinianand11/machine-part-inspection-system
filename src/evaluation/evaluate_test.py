from pathlib import Path
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    ROOT
    / "models"
    / "best-yolo26s.pt"
)

DATA_YAML = ROOT / "data/patch_dataset/data.yaml"
OUTPUT_DIR = ROOT / "runs/evaluation/final_test_yolo26s"
IMAGE_SIZE = 640

# Replace these with the best values from validation tuning
CONFIDENCE = 0.19
NMS_IOU = 0.45


def main():

    model = YOLO(str(MODEL_PATH))

    print("=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)

    print(f"Model      : {MODEL_PATH}")
    print(f"Confidence : {CONFIDENCE}")
    print(f"NMS IoU    : {NMS_IOU}")

    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        iou=NMS_IOU,
        device="cpu",
        workers=0,
        plots=True,
        verbose=True,
        project=str(OUTPUT_DIR),
        name="final_test",
        exist_ok=True
    )

    box = metrics.box

    print("\n" + "=" * 60)
    print("OVERALL TEST RESULTS")
    print("=" * 60)

    print(f"Precision : {box.mp:.4f}")
    print(f"Recall    : {box.mr:.4f}")
    print(f"mAP50     : {box.map50:.4f}")
    print(f"mAP50-95  : {box.map:.4f}")

    print("\n" + "=" * 60)
    print("PER-CLASS RESULTS")
    print("=" * 60)

    class_names = model.names

    for class_id, class_name in class_names.items():

        precision = box.p[class_id]
        recall = box.r[class_id]
        map50 = box.ap50[class_id]
        map5095 = box.ap[class_id]

        print(f"\nClass: {class_name}")

        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"mAP50     : {map50:.4f}")
        print(f"mAP50-95  : {map5095:.4f}")

    print("\n" + "=" * 60)
    print("TEST EVALUATION COMPLETED")
    print("=" * 60)

    print(f"\nResults directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()