from pathlib import Path
import xml.etree.ElementTree as ET
import shutil

ROOT = Path(__file__).resolve().parents[2]

SOURCE_IMAGES = ROOT / "data/annotated/test_frames/qc"
SOURCE_XML = ROOT / "data/annotated/test_frames/xml"

OUTPUT_IMAGES = ROOT / "data/yolo_dataset/images/test"
OUTPUT_LABELS = ROOT / "data/yolo_dataset/labels/test"

CLASSES = {
    "scratch": 0,
    "dent": 1,
}

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]


def find_image(filename):
    for ext in IMAGE_EXTENSIONS:
        path = SOURCE_IMAGES / (Path(filename).stem + ext)

        if path.exists():
            return path

    return None


def convert_box(box, image_width, image_height):
    xmin = float(box.find("xmin").text)
    ymin = float(box.find("ymin").text)
    xmax = float(box.find("xmax").text)
    ymax = float(box.find("ymax").text)

    # Clip bounding box to image boundaries
    xmin = max(0, min(xmin, image_width))
    ymin = max(0, min(ymin, image_height))
    xmax = max(0, min(xmax, image_width))
    ymax = max(0, min(ymax, image_height))

    if xmax <= xmin or ymax <= ymin:
        return None

    center_x = ((xmin + xmax) / 2) / image_width
    center_y = ((ymin + ymax) / 2) / image_height

    width = (xmax - xmin) / image_width
    height = (ymax - ymin) / image_height

    return center_x, center_y, width, height


def main():
    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

    xml_files = list(SOURCE_XML.glob("*.xml"))

    print(f"Test XML annotations found: {len(xml_files)}")

    converted = 0
    skipped = 0
    class_counts = {"scratch": 0, "dent": 0}

    for xml_path in xml_files:

        tree = ET.parse(xml_path)
        root = tree.getroot()

        filename = root.find("filename").text
        image_path = find_image(filename)

        if image_path is None:
            print(f"[SKIP] Image missing: {filename}")
            skipped += 1
            continue

        size = root.find("size")

        image_width = int(size.find("width").text)
        image_height = int(size.find("height").text)

        yolo_lines = []

        for obj in root.findall("object"):

            class_name = obj.find("name").text.strip().lower()

            if class_name not in CLASSES:
                print(f"[WARNING] Unknown class: {class_name}")
                continue

            box = obj.find("bndbox")

            converted_box = convert_box(
                box,
                image_width,
                image_height
            )

            if converted_box is None:
                continue

            class_id = CLASSES[class_name]

            line = (
                f"{class_id} "
                f"{converted_box[0]:.6f} "
                f"{converted_box[1]:.6f} "
                f"{converted_box[2]:.6f} "
                f"{converted_box[3]:.6f}"
            )

            yolo_lines.append(line)
            class_counts[class_name] += 1

        # Copy test image
        shutil.copy2(
            image_path,
            OUTPUT_IMAGES / image_path.name
        )

        # Write YOLO label file
        label_path = OUTPUT_LABELS / f"{image_path.stem}.txt"

        label_path.write_text(
            "\n".join(yolo_lines),
            encoding="utf-8"
        )

        converted += 1

    print("\nConversion completed")

    print(f"Converted images : {converted}")
    print(f"Skipped images   : {skipped}")
    print(f"Scratch objects : {class_counts['scratch']}")
    print(f"Dent objects    : {class_counts['dent']}")


if __name__ == "__main__":
    main()