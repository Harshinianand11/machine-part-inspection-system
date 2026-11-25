
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "yolo_dataset"

CLASSES = {
    0: "scratch",
    1: "dent",
}


def visualize_split(split):

    image_dir = DATA_DIR / "images" / split
    label_dir = DATA_DIR / "labels" / split

    output_dir = ROOT / "runs" / "annotation_audit" / split

    output_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in image_extensions
    ]

    print(f"\nAuditing {split} dataset")
    print(f"Images found: {len(images)}")

    total_objects = 0
    class_counts = {0: 0, 1: 0}
    invalid_labels = 0

    for image_path in images:

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():

            print(f"[MISSING LABEL] {image_path.name}")
            invalid_labels += 1
            continue

        image = Image.open(image_path).convert("RGB")

        width, height = image.size

        draw = ImageDraw.Draw(image)

        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except OSError:
            font = ImageFont.load_default()

        with open(label_path, "r", encoding="utf-8") as f:

            lines = f.readlines()

        for line_number, line in enumerate(lines, start=1):

            parts = line.strip().split()

            if len(parts) != 5:

                print(
                    f"[INVALID FORMAT] {label_path.name}, "
                    f"line {line_number}"
                )

                invalid_labels += 1
                continue

            try:

                class_id = int(parts[0])

                x_center = float(parts[1])
                y_center = float(parts[2])

                box_width = float(parts[3])
                box_height = float(parts[4])

            except ValueError:

                print(
                    f"[INVALID VALUES] {label_path.name}, "
                    f"line {line_number}"
                )

                invalid_labels += 1
                continue

            if class_id not in CLASSES:

                print(
                    f"[UNKNOWN CLASS] {label_path.name}: "
                    f"{class_id}"
                )

                invalid_labels += 1
                continue

            # Verify normalized coordinates
            if not all(
                0 <= v <= 1
                for v in [
                    x_center,
                    y_center,
                    box_width,
                    box_height,
                ]
            ):

                print(
                    f"[OUT OF RANGE] {label_path.name}, "
                    f"line {line_number}"
                )

                invalid_labels += 1
                continue

            # Convert YOLO format to pixel coordinates
            xmin = (x_center - box_width / 2) * width
            ymin = (y_center - box_height / 2) * height

            xmax = (x_center + box_width / 2) * width
            ymax = (y_center + box_height / 2) * height

            # Draw bounding box
            draw.rectangle(
                [xmin, ymin, xmax, ymax],
                outline="lime",
                width=3,
            )

            label = CLASSES[class_id]

            draw.text(
                (xmin, max(0, ymin - 22)),
                label,
                fill="yellow",
                font=font,
                stroke_width=1,
                stroke_fill="black",
            )

            total_objects += 1
            class_counts[class_id] += 1

        output_path = output_dir / image_path.name

        image.save(output_path)

    print("\nAudit summary")
    print("-" * 40)

    print(f"Images             : {len(images)}")
    print(f"Objects            : {total_objects}")
    print(f"Scratch instances  : {class_counts[0]}")
    print(f"Dent instances     : {class_counts[1]}")
    print(f"Invalid labels     : {invalid_labels}")

    print(f"\nVisualizations saved to:")
    print(output_dir)


if __name__ == "__main__":

    visualize_split("train")
    visualize_split("val")
