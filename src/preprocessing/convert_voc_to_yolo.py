import xml.etree.ElementTree as ET
from pathlib import Path
import shutil

from PIL import Image


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = ROOT / "data" / "annotated" / "validation_frames"

IMAGE_DIR = SOURCE_DIR / "qc"
XML_DIR = SOURCE_DIR / "xml"

OUTPUT_DIR = ROOT / "data" / "yolo_dataset" 

OUTPUT_IMAGES = OUTPUT_DIR / "images" / "validate"
OUTPUT_LABELS = OUTPUT_DIR / "labels" / "validate"

DATA_YAML = OUTPUT_DIR / "data-validation.yaml"


# ============================================================
# CLASS MAPPING
# ============================================================

CLASS_MAP = {
    "scratch": 0,
    "dent": 1,
}

SUPPORTED_IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
]


# ============================================================
# HELPER: FIND CORRESPONDING IMAGE
# ============================================================

def find_image(image_name: str) -> Path | None:

    image_path = IMAGE_DIR / image_name

    if image_path.exists():
        return image_path

    # Search using the filename stem if extension differs
    image_stem = Path(image_name).stem

    for extension in SUPPORTED_IMAGE_EXTENSIONS:

        candidate = IMAGE_DIR / f"{image_stem}{extension}"

        if candidate.exists():
            return candidate

    return None


# ============================================================
# HELPER: CONVERT VOC BBOX TO YOLO FORMAT
# ============================================================

def convert_bbox(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    image_width: int,
    image_height: int,
):

    # Clip coordinates to image boundaries
    xmin = max(0, min(xmin, image_width))
    ymin = max(0, min(ymin, image_height))

    xmax = max(0, min(xmax, image_width))
    ymax = max(0, min(ymax, image_height))

    # Reject invalid bounding boxes
    if xmax <= xmin or ymax <= ymin:
        return None

    # Bounding box center
    x_center = (xmin + xmax) / 2
    y_center = (ymin + ymax) / 2

    # Bounding box dimensions
    bbox_width = xmax - xmin
    bbox_height = ymax - ymin

    # Normalize coordinates
    x_center /= image_width
    y_center /= image_height

    bbox_width /= image_width
    bbox_height /= image_height

    return (
        x_center,
        y_center,
        bbox_width,
        bbox_height,
    )


# ============================================================
# MAIN CONVERSION FUNCTION
# ============================================================

def convert_dataset():

    # Create output directories
    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

    # Correct initialization: all counters are integers
    converted = 0
    skipped = 0

    scratch_count = 0
    dent_count = 0

    xml_files = list(XML_DIR.glob("*.xml"))

    print(f"XML annotations found: {len(xml_files)}")

    # ========================================================
    # PROCESS EACH XML FILE
    # ========================================================

    for xml_file in xml_files:

        try:

            tree = ET.parse(xml_file)
            root = tree.getroot()

        except ET.ParseError as e:

            print(f"[ERROR] Invalid XML: {xml_file.name}")
            print(f"        {e}")

            skipped += 1
            continue

        # Get image filename from XML
        filename_element = root.find("filename")

        if filename_element is None or not filename_element.text:

            print(f"[SKIPPED] Missing filename: {xml_file.name}")

            skipped += 1
            continue

        image_name = filename_element.text.strip()

        image_path = find_image(image_name)

        if image_path is None:

            print(f"[SKIPPED] Image not found: {image_name}")

            skipped += 1
            continue

        # Read actual image dimensions
        try:

            with Image.open(image_path) as image:

                image_width, image_height = image.size

        except Exception as e:

            print(f"[SKIPPED] Unable to read image: {image_path.name}")
            print(f"          {e}")

            skipped += 1
            continue

        if image_width <= 0 or image_height <= 0:

            print(f"[SKIPPED] Invalid image dimensions: {image_path.name}")

            skipped += 1
            continue

        yolo_annotations = []

        # ====================================================
        # PROCESS OBJECTS IN XML
        # ====================================================

        for obj in root.findall("object"):

            name_element = obj.find("name")

            if name_element is None or not name_element.text:

                continue

            class_name = name_element.text.strip().lower()

            # Ignore classes not present in CLASS_MAP
            if class_name not in CLASS_MAP:

                print(
                    f"[WARNING] Unknown class '{class_name}' "
                    f"in {xml_file.name}"
                )

                continue

            bbox = obj.find("bndbox")

            if bbox is None:

                print(
                    f"[WARNING] Missing bounding box "
                    f"in {xml_file.name}"
                )

                continue

            try:

                xmin = float(bbox.find("xmin").text)
                ymin = float(bbox.find("ymin").text)

                xmax = float(bbox.find("xmax").text)
                ymax = float(bbox.find("ymax").text)

            except (AttributeError, TypeError, ValueError):

                print(
                    f"[WARNING] Invalid bounding box "
                    f"in {xml_file.name}"
                )

                continue

            # Convert VOC bbox -> YOLO bbox
            converted_bbox = convert_bbox(
                xmin,
                ymin,
                xmax,
                ymax,
                image_width,
                image_height,
            )

            if converted_bbox is None:

                print(
                    f"[WARNING] Invalid bbox in "
                    f"{xml_file.name}"
                )

                continue

            x_center, y_center, width, height = converted_bbox

            class_id = CLASS_MAP[class_name]

            yolo_annotations.append(
                f"{class_id} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{width:.6f} "
                f"{height:.6f}"
            )

            # Count object instances
            if class_name == "scratch":
                scratch_count += 1

            elif class_name == "dent":
                dent_count += 1

        # ====================================================
        # COPY IMAGE TO YOLO DATASET
        # ====================================================

        output_image_path = OUTPUT_IMAGES / image_path.name

        shutil.copy2(
            image_path,
            output_image_path,
        )

        # ====================================================
        # WRITE YOLO LABEL FILE
        # ====================================================

        output_label_path = (
            OUTPUT_LABELS / f"{image_path.stem}.txt"
        )

        with open(
            output_label_path,
            "w",
            encoding="utf-8",
        ) as label_file:

            label_file.write(
                "\n".join(yolo_annotations)
            )

        converted += 1

        print(
            f"[OK] {image_path.name} "
            f"-> {len(yolo_annotations)} objects"
        )

    # ========================================================
    # GENERATE DATA.YAML
    # ========================================================

    yaml_content = f"""path: {OUTPUT_DIR.as_posix()}
        train: images/validation
        val: images/validation

        names:
        0: scratch
        1: dent
        """

    with open(
        DATA_YAML,
        "w",
        encoding="utf-8",
    ) as yaml_file:

        yaml_file.write(yaml_content)

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 50)
    print("YOLO DATASET CONVERSION SUMMARY")
    print("=" * 50)

    print(f"XML files found      : {len(xml_files)}")
    print(f"Images converted     : {converted}")
    print(f"Files skipped        : {skipped}")

    print(f"Scratch instances    : {scratch_count}")
    print(f"Dent instances       : {dent_count}")

    print(f"\nOutput images        : {OUTPUT_IMAGES}")
    print(f"Output labels        : {OUTPUT_LABELS}")
    print(f"Dataset YAML         : {DATA_YAML}")

    print("\nConversion completed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    convert_dataset()
