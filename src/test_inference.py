from pathlib import Path
from PIL import Image
from inference.detection_engine import run_image_inference
from inference.model_registry import get_available_models


ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = ROOT / "test_images" / "sample-2.jpg"
OUTPUT_PATH = ROOT / "outputs" / "images" / "sample_2_annotated.jpg"


def main():

    print("=" * 60)
    print("MACHINE PART DEFECT DETECTION")
    print("=" * 60)

    available_models = get_available_models()

    print("\nAvailable models:")

    for model_id, config in available_models.items():
        print(f"- {model_id}: {config['name']}")

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Test image not found: {IMAGE_PATH}"
        )

    image = Image.open(IMAGE_PATH)

    # Start with the final V5 model.
    output = run_image_inference(
        image=image,
        model_id="yolo26s_v5",
        image_size=640,
        device="cpu",
    )

    metadata = output["metadata"]
    annotated_image = output["annotated_image"]

    print("\nIMAGE DIMENSIONS")
    print(metadata.image_width, "x", metadata.image_height)

    print("Tiles processed:", metadata.tiles_processed)


    print("\nDETECTIONS")
    for detection in metadata.detections:
        print(detection.to_dict())

    print("\nINFERENCE RESULTS")
    print("-" * 60)

    print(f"Model: {metadata.model_name}")

    print(
        f"Image dimensions: "
        f"{metadata.image_width} x {metadata.image_height}"
    )

    print(f"Inference time: {metadata.inference_time_ms} ms")

    print(f"Total detections: {metadata.total_detections}")

    print("\nClass counts:")

    for class_name, count in metadata.class_counts.items():
        print(f"{class_name}: {count}")

    print("\nIndividual detections:")

    for detection in metadata.detections:
        print(detection.to_dict())

    Image.fromarray(annotated_image).save(OUTPUT_PATH)

    print(f"\nAnnotated image saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
