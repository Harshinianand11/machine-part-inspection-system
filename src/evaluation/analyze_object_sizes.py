
from pathlib import Path
from collections import defaultdict
from PIL import Image
import statistics


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "yolo_dataset"

SPLITS = ["train", "val"]

CLASS_NAMES = {
    0: "scratch",
    1: "dent",
}

IMAGE_SIZES = [416, 640]


def analyze_split(split):

    image_dir = DATA_DIR / "images" / split
    label_dir = DATA_DIR / "labels" / split

    stats = defaultdict(list)

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
    }

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in image_extensions
    ]

    print(f"\n{'=' * 65}")
    print(f"OBJECT SIZE ANALYSIS: {split.upper()}")
    print(f"{'=' * 65}")

    for image_path in images:

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        with Image.open(image_path) as image:

            original_width, original_height = image.size

        # Ultralytics letterbox scaling
        for imgsz in IMAGE_SIZES:

            scale = min(
                imgsz / original_width,
                imgsz / original_height,
            )

            resized_width = original_width * scale
            resized_height = original_height * scale

        with open(label_path, "r", encoding="utf-8") as f:

            for line in f:

                parts = line.strip().split()

                if len(parts) != 5:
                    continue

                class_id = int(parts[0])

                box_width_norm = float(parts[3])
                box_height_norm = float(parts[4])

                # Original pixel dimensions
                box_width_original = (
                    box_width_norm * original_width
                )

                box_height_original = (
                    box_height_norm * original_height
                )

                stats[class_id].append(
                    (
                        box_width_original,
                        box_height_original,
                    )
                )

                # Resized dimensions for each target imgsz
                for imgsz in IMAGE_SIZES:

                    scale = min(
                        imgsz / original_width,
                        imgsz / original_height,
                    )

                    box_width_resized = (
                        box_width_original * scale
                    )

                    box_height_resized = (
                        box_height_original * scale
                    )

                    stats[(class_id, imgsz)].append(
                        (
                            box_width_resized,
                            box_height_resized,
                        )
                    )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    for class_id, class_name in CLASS_NAMES.items():

        original_sizes = stats[class_id]

        if not original_sizes:
            continue

        print(f"\nClass: {class_name}")
        print(f"Objects: {len(original_sizes)}")

        widths = [w for w, h in original_sizes]
        heights = [h for w, h in original_sizes]

        print("\nOriginal image dimensions:")

        print(
            f"  Width  - median: "
            f"{statistics.median(widths):.2f}px"
        )

        print(
            f"  Height - median: "
            f"{statistics.median(heights):.2f}px"
        )

        for imgsz in IMAGE_SIZES:

            resized_sizes = stats[(class_id, imgsz)]

            widths = [w for w, h in resized_sizes]
            heights = [h for w, h in resized_sizes]

            min_dimensions = [
                min(w, h)
                for w, h in resized_sizes
            ]

            total = len(min_dimensions)

            print(f"\n  At imgsz={imgsz}:")

            print(
                f"    Median width: "
                f"{statistics.median(widths):.2f}px"
            )

            print(
                f"    Median height: "
                f"{statistics.median(heights):.2f}px"
            )

            print(
                f"    Median shortest dimension: "
                f"{statistics.median(min_dimensions):.2f}px"
            )

            for threshold in [4, 8, 12, 16]:

                count = sum(
                    d < threshold
                    for d in min_dimensions
                )

                percentage = count / total * 100

                print(
                    f"    Objects with shortest dimension "
                    f"< {threshold}px: "
                    f"{count}/{total} "
                    f"({percentage:.1f}%)"
                )


if __name__ == "__main__":

    for split in SPLITS:
        analyze_split(split)
