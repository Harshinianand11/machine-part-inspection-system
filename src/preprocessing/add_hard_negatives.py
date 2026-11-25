from pathlib import Path
import shutil
import cv2

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "hard_negative_samples"
TRAIN_IMAGE_DIR = (
    ROOT / "data" / "patch_dataset" / "images" / "train"
)

TRAIN_LABEL_DIR = (
    ROOT / "data" / "patch_dataset" / "labels" / "train"
)

PREFIX = "hardneg"

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}


# ============================================================
# MAIN
# ============================================================

def main():

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Source directory does not exist: {SOURCE_DIR}"
        )

    TRAIN_IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TRAIN_LABEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    samples = sorted(
        [
            p for p in SOURCE_DIR.iterdir()
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )

    if not samples:
        raise RuntimeError(
            "No images found in hard_negative_samples."
        )

    copied = 0
    skipped = 0

    print("=" * 60)
    print("HARD NEGATIVE DATASET INTEGRATION")
    print("=" * 60)

    print(f"Source directory: {SOURCE_DIR}")
    print(f"Samples found   : {len(samples)}")

    for index, source_image in enumerate(samples, start=1):

        # Validate image readability
        image = cv2.imread(str(source_image))

        if image is None:

            print(
                f"[SKIPPED] Unreadable image: "
                f"{source_image.name}"
            )

            skipped += 1
            continue

        # Unique destination filename
        new_filename = (
            f"{PREFIX}_{index:04d}"
            f"{source_image.suffix.lower()}"
        )

        destination_image = (
            TRAIN_IMAGE_DIR / new_filename
        )

        destination_label = (
            TRAIN_LABEL_DIR
            / f"{PREFIX}_{index:04d}.txt"
        )

        # Prevent overwriting existing data
        if destination_image.exists():

            print(
                f"[SKIPPED] Destination already exists: "
                f"{destination_image.name}"
            )

            skipped += 1
            continue

        # Copy image
        shutil.copy2(
            source_image,
            destination_image
        )

        # Create empty YOLO annotation
        destination_label.touch()

        copied += 1

        height, width = image.shape[:2]

        print(
            f"[ADDED] {new_filename} "
            f"({width}x{height})"
        )

    print("\n" + "=" * 60)
    print("INTEGRATION SUMMARY")
    print("=" * 60)

    print(f"Total samples : {len(samples)}")
    print(f"Added        : {copied}")
    print(f"Skipped      : {skipped}")

    print(f"\nImages added to:")
    print(TRAIN_IMAGE_DIR)

    print(f"\nEmpty labels created in:")
    print(TRAIN_LABEL_DIR)

    print("\nIntegration completed.")


if __name__ == "__main__":
    main()
