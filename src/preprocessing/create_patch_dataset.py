from pathlib import Path
from collections import defaultdict
from PIL import Image
import random

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

# Existing YOLO-converted dataset
SOURCE_DIR = ROOT / "data" / "yolo_dataset"

# Patch dataset output
OUTPUT_DIR = ROOT / "data" / "patch_dataset"

# ONLY training split
SPLIT = "val"

PATCH_SIZE = 640
STRIDE = 512

NEGATIVE_PATCHES_PER_IMAGE = 2

SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
}


# ============================================================
# GRID GENERATION
# ============================================================

def generate_positions(length, patch_size, stride):

    if length < patch_size:

        raise ValueError(
            f"Image dimension {length} is smaller "
            f"than patch size {patch_size}"
        )

    positions = list(
        range(0, length - patch_size + 1, stride)
    )

    final_position = length - patch_size

    if positions[-1] != final_position:

        positions.append(final_position)

    return positions


# ============================================================
# LOAD YOLO LABELS
# ============================================================

def load_labels(label_path, image_width, image_height):

    objects = []

    if not label_path.exists():

        print(f"WARNING: Missing label file: {label_path.name}")

        return objects

    with open(label_path, "r", encoding="utf-8") as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) != 5:
                continue

            class_id = int(parts[0])

            xc = float(parts[1]) * image_width
            yc = float(parts[2]) * image_height

            bw = float(parts[3]) * image_width
            bh = float(parts[4]) * image_height

            xmin = xc - bw / 2
            ymin = yc - bh / 2

            xmax = xc + bw / 2
            ymax = yc + bh / 2

            objects.append(
                {
                    "class_id": class_id,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                }
            )

    return objects


# ============================================================
# PATCH LABEL CONVERSION
# ============================================================

def convert_objects_to_patch(
    objects,
    patch_x,
    patch_y,
    patch_size,
):

    patch_objects = []

    patch_xmax = patch_x + patch_size
    patch_ymax = patch_y + patch_size

    for obj in objects:

        xmin = obj["xmin"]
        ymin = obj["ymin"]

        xmax = obj["xmax"]
        ymax = obj["ymax"]

        # Original bounding-box center
        center_x = (xmin + xmax) / 2
        center_y = (ymin + ymax) / 2

        # Assign object only if its center lies inside patch
        if not (
            patch_x <= center_x < patch_xmax
            and patch_y <= center_y < patch_ymax
        ):
            continue

        # Translate original coordinates to patch coordinates
        xmin_local = xmin - patch_x
        ymin_local = ymin - patch_y

        xmax_local = xmax - patch_x
        ymax_local = ymax - patch_y

        # Clip bounding box to patch boundaries
        xmin_local = max(0, xmin_local)
        ymin_local = max(0, ymin_local)

        xmax_local = min(patch_size, xmax_local)
        ymax_local = min(patch_size, ymax_local)

        box_width = xmax_local - xmin_local
        box_height = ymax_local - ymin_local

        if box_width <= 0 or box_height <= 0:
            continue

        xc_local = (
            xmin_local + xmax_local
        ) / 2

        yc_local = (
            ymin_local + ymax_local
        ) / 2

        # Normalize coordinates
        patch_objects.append(
            (
                obj["class_id"],
                xc_local / patch_size,
                yc_local / patch_size,
                box_width / patch_size,
                box_height / patch_size,
            )
        )

    return patch_objects


# ============================================================
# SAVE PATCH
# ============================================================

def save_patch(
    image,
    patch_x,
    patch_y,
    patch_size,
    output_image_path,
    output_label_path,
    patch_objects,
):

    crop = image.crop(
        (
            patch_x,
            patch_y,
            patch_x + patch_size,
            patch_y + patch_size,
        )
    )

    crop.save(output_image_path, quality=95)

    with open(
        output_label_path,
        "w",
        encoding="utf-8",
    ) as f:

        for obj in patch_objects:

            class_id, xc, yc, bw, bh = obj

            f.write(
                f"{class_id} "
                f"{xc:.6f} "
                f"{yc:.6f} "
                f"{bw:.6f} "
                f"{bh:.6f}\n"
            )


# ============================================================
# PROCESS TRAINING SPLIT ONLY
# ============================================================

def process_training_split():

    random.seed(SEED)

    source_images = (
        SOURCE_DIR
        / "images"
        / SPLIT
    )

    source_labels = (
        SOURCE_DIR
        / "labels"
        / SPLIT
    )

    output_images = (
        OUTPUT_DIR
        / "images"
        / SPLIT
    )

    output_labels = (
        OUTPUT_DIR
        / "labels"
        / SPLIT
    )

    # --------------------------------------------------------
    # Validate source
    # --------------------------------------------------------

    if not source_images.exists():

        raise FileNotFoundError(
            f"Training images directory not found:\n{source_images}"
        )

    if not source_labels.exists():

        raise FileNotFoundError(
            f"Training labels directory not found:\n{source_labels}"
        )

    # --------------------------------------------------------
    # Prevent accidental mixing with old patch data
    # --------------------------------------------------------

    if output_images.exists() and any(output_images.iterdir()):

        raise RuntimeError(
            f"Output image directory is not empty:\n"
            f"{output_images}\n\n"
            f"Move/delete existing patches before running."
        )

    if output_labels.exists() and any(output_labels.iterdir()):

        raise RuntimeError(
            f"Output label directory is not empty:\n"
            f"{output_labels}\n\n"
            f"Move/delete existing patches before running."
        )

    output_images.mkdir(
        parents=True,
        exist_ok=True
    )

    output_labels.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load training images
    # --------------------------------------------------------

    images = sorted(
        [
            p for p in source_images.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )

    if not images:

        raise RuntimeError("No training images found.")

    positive_patch_count = 0
    negative_patch_count = 0

    total_objects = defaultdict(int)

    print("\nProcessing TRAINING split only")
    print(f"Source images: {len(images)}")

    # --------------------------------------------------------
    # Process each image
    # --------------------------------------------------------

    for image_path in images:

        label_path = (
            source_labels
            / f"{image_path.stem}.txt"
        )

        with Image.open(image_path) as source_image:

            image = source_image.convert("RGB")

            width, height = image.size

            if width < PATCH_SIZE or height < PATCH_SIZE:

                raise ValueError(
                    f"Image too small for patching: "
                    f"{image_path.name} "
                    f"({width}x{height})"
                )

            objects = load_labels(
                label_path,
                width,
                height,
            )

            x_positions = generate_positions(
                width,
                PATCH_SIZE,
                STRIDE,
            )

            y_positions = generate_positions(
                height,
                PATCH_SIZE,
                STRIDE,
            )

            positive_candidates = []
            negative_candidates = []

            # ------------------------------------------------
            # Generate patch candidates
            # ------------------------------------------------

            for patch_y in y_positions:

                for patch_x in x_positions:

                    patch_objects = convert_objects_to_patch(
                        objects,
                        patch_x,
                        patch_y,
                        PATCH_SIZE,
                    )

                    # Positive patch
                    if patch_objects:

                        positive_candidates.append(
                            (
                                patch_x,
                                patch_y,
                                patch_objects,
                            )
                        )

                    else:

                        # Verify no GT box intersects this patch
                        intersects_any_object = False

                        patch_xmax = (
                            patch_x + PATCH_SIZE
                        )

                        patch_ymax = (
                            patch_y + PATCH_SIZE
                        )

                        for obj in objects:

                            if (
                                obj["xmax"] > patch_x
                                and obj["xmin"] < patch_xmax
                                and obj["ymax"] > patch_y
                                and obj["ymin"] < patch_ymax
                            ):

                                intersects_any_object = True

                                break

                        # Only genuinely empty patches
                        if not intersects_any_object:

                            negative_candidates.append(
                                (
                                    patch_x,
                                    patch_y,
                                )
                            )

            # ------------------------------------------------
            # Save positive patches
            # ------------------------------------------------

            for index, (
                patch_x,
                patch_y,
                patch_objects,
            ) in enumerate(positive_candidates):

                patch_name = (
                    f"{image_path.stem}"
                    f"_x{patch_x}"
                    f"_y{patch_y}"
                    f"_p{index}"
                )

                output_image_path = (
                    output_images
                    / f"{patch_name}.jpg"
                )

                output_label_path = (
                    output_labels
                    / f"{patch_name}.txt"
                )

                save_patch(
                    image,
                    patch_x,
                    patch_y,
                    PATCH_SIZE,
                    output_image_path,
                    output_label_path,
                    patch_objects,
                )

                positive_patch_count += 1

                for obj in patch_objects:

                    class_id = obj[0]

                    total_objects[class_id] += 1

            # ------------------------------------------------
            # Save selected negative patches
            # ------------------------------------------------

            negative_candidates = list(
                set(negative_candidates)
            )

            selected_negatives = random.sample(
                negative_candidates,
                min(
                    NEGATIVE_PATCHES_PER_IMAGE,
                    len(negative_candidates),
                ),
            )

            for index, (
                patch_x,
                patch_y,
            ) in enumerate(selected_negatives):

                patch_name = (
                    f"{image_path.stem}"
                    f"_negative"
                    f"_x{patch_x}"
                    f"_y{patch_y}"
                    f"_p{index}"
                )

                output_image_path = (
                    output_images
                    / f"{patch_name}.jpg"
                )

                output_label_path = (
                    output_labels
                    / f"{patch_name}.txt"
                )

                save_patch(
                    image,
                    patch_x,
                    patch_y,
                    PATCH_SIZE,
                    output_image_path,
                    output_label_path,
                    [],
                )

                negative_patch_count += 1

            print(
                f"{image_path.name}: "
                f"{len(positive_candidates)} positive, "
                f"{len(selected_negatives)} negative patches"
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 55)

    print("TRAINING PATCH GENERATION SUMMARY")

    print("=" * 55)

    print(f"Original training images: {len(images)}")

    print(f"Positive patches: {positive_patch_count}")

    print(f"Negative patches: {negative_patch_count}")

    print(
        f"Total patches: "
        f"{positive_patch_count + negative_patch_count}"
    )

    print(f"Scratch instances: {total_objects[0]}")

    print(f"Dent instances: {total_objects[1]}")

    print(f"\nImages directory: {output_images}")

    print(f"Labels directory: {output_labels}")

    print("=" * 55)


# ============================================================
# CREATE TRAINING-ONLY YAML
# ============================================================

def create_train_only_yaml():

    yaml_path = OUTPUT_DIR / "train_only.yaml"

    root_path = OUTPUT_DIR.as_posix()

    content = (
        f"path: {root_path}\n"
        f"train: images/train\n"
        f"names:\n"
        f"  0: scratch\n"
        f"  1: dent\n"
    )

    with open(
        yaml_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(content)

    print(f"\nTraining-only YAML created: {yaml_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print("TRAINING PATCH DATASET GENERATION")

    print("=" * 60)

    print(f"Patch size: {PATCH_SIZE}")

    print(f"Stride: {STRIDE}")

    print(f"Overlap: {PATCH_SIZE - STRIDE}")

    print(f"Negative patches/image: {NEGATIVE_PATCHES_PER_IMAGE}")

    process_training_split()

    create_train_only_yaml()

    print("\nTraining patch generation completed successfully.")


if __name__ == "__main__":

    main()
