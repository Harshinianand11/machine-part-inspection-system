from pathlib import Path
from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[2]

SOURCE_IMAGES = ROOT / "data/yolo_dataset/images/test"
SOURCE_LABELS = ROOT / "data/yolo_dataset/labels/test"

OUTPUT_IMAGES = ROOT / "data/patch_dataset/images/test"
OUTPUT_LABELS = ROOT / "data/patch_dataset/labels/test"

PATCH_SIZE = 640
STRIDE = 512

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_patch_positions(size):

    if size <= PATCH_SIZE:
        return [0]

    positions = list(
        range(0, size - PATCH_SIZE + 1, STRIDE)
    )

    final_position = size - PATCH_SIZE

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def load_labels(label_path, image_width, image_height):

    objects = []

    if not label_path.exists():
        return objects

    for line in label_path.read_text().splitlines():

        parts = line.strip().split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])

        cx, cy, bw, bh = map(float, parts[1:])

        xmin = (cx - bw / 2) * image_width
        ymin = (cy - bh / 2) * image_height

        xmax = (cx + bw / 2) * image_width
        ymax = (cy + bh / 2) * image_height

        objects.append(
            (class_id, xmin, ymin, xmax, ymax)
        )

    return objects


def convert_objects_to_patch(
    objects,
    patch_x,
    patch_y,
    patch_width,
    patch_height
):

    patch_labels = []

    for class_id, xmin, ymin, xmax, ymax in objects:

        # Intersection with patch
        ixmin = max(xmin, patch_x)
        iymin = max(ymin, patch_y)

        ixmax = min(xmax, patch_x + patch_width)
        iymax = min(ymax, patch_y + patch_height)

        if ixmax <= ixmin or iymax <= iymin:
            continue

        # Convert coordinates to patch-relative
        ixmin -= patch_x
        iymin -= patch_y

        ixmax -= patch_x
        iymax -= patch_y

        # Clip
        ixmin = max(0, min(ixmin, patch_width))
        iymin = max(0, min(iymin, patch_height))

        ixmax = max(0, min(ixmax, patch_width))
        iymax = max(0, min(iymax, patch_height))

        box_width = ixmax - ixmin
        box_height = iymax - iymin

        if box_width < 2 or box_height < 2:
            continue

        cx = (ixmin + ixmax) / 2 / patch_width
        cy = (iymin + iymax) / 2 / patch_height

        bw = box_width / patch_width
        bh = box_height / patch_height

        patch_labels.append(
            f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        )

    return patch_labels


def main():

    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

    image_files = [
        p for p in SOURCE_IMAGES.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print(f"Test images: {len(image_files)}")

    total_patches = 0
    positive_patches = 0
    negative_patches = 0

    for image_path in image_files:

        label_path = SOURCE_LABELS / f"{image_path.stem}.txt"

        image = Image.open(image_path).convert("RGB")

        width, height = image.size

        objects = load_labels(
            label_path,
            width,
            height
        )

        x_positions = get_patch_positions(width)
        y_positions = get_patch_positions(height)

        for y in y_positions:

            for x in x_positions:

                # Crop patch
                patch = image.crop(
                    (x, y, x + PATCH_SIZE, y + PATCH_SIZE)
                )

                # Padding if image is smaller than patch
                if patch.size != (PATCH_SIZE, PATCH_SIZE):

                    padded = Image.new(
                        "RGB",
                        (PATCH_SIZE, PATCH_SIZE),
                        (0, 0, 0)
                    )

                    padded.paste(patch, (0, 0))
                    patch = padded

                patch_labels = convert_objects_to_patch(
                    objects,
                    x,
                    y,
                    PATCH_SIZE,
                    PATCH_SIZE
                )

                patch_name = (
                    f"{image_path.stem}"
                    f"_x{x}_y{y}"
                )

                patch_image_path = (
                    OUTPUT_IMAGES / f"{patch_name}.jpg"
                )

                patch_label_path = (
                    OUTPUT_LABELS / f"{patch_name}.txt"
                )

                patch.save(
                    patch_image_path,
                    quality=95
                )

                patch_label_path.write_text(
                    "\n".join(patch_labels),
                    encoding="utf-8"
                )

                total_patches += 1

                if patch_labels:
                    positive_patches += 1
                else:
                    negative_patches += 1

        print(
            f"Processed: {image_path.name} | "
            f"Objects: {len(objects)}"
        )

    # Update dataset.yaml
    dataset_yaml = {
        "path": str(ROOT / "data/patch_dataset"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "scratch",
            1: "dent"
        }
    }

    yaml_path = ROOT / "data/patch_dataset/data.yaml"

    with open(yaml_path, "w") as f:
        yaml.dump(dataset_yaml, f, sort_keys=False)

    print("\nTEST PATCH GENERATION COMPLETED")
    print("=" * 40)

    print(f"Total patches    : {total_patches}")
    print(f"Positive patches : {positive_patches}")
    print(f"Negative patches : {negative_patches}")

    print(f"\nDataset YAML: {yaml_path}")


if __name__ == "__main__":
    main()