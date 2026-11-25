
from time import perf_counter

import numpy as np
from PIL import Image

from .model_registry import (
    get_model_config,
    load_model,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_NMS_IOU,
    CLASS_NAMES,
)

from .image_preprocessor import prepare_image

from .postprocessor import (
    extract_detections,
    annotate_image,
    apply_class_aware_nms,
)

from .schemas import Detection, InferenceResponse


DEFAULT_TILE_SIZE = 640
DEFAULT_TILE_STRIDE = 512
DEFAULT_BATCH_SIZE = 8


def _get_tile_positions(
    image_dimension: int,
    tile_size: int,
    stride: int,
) -> list[int]:
    """
    Generate tile start positions while ensuring the final tile
    reaches the image boundary.
    """

    if image_dimension <= tile_size:
        return [0]

    positions = list(
        range(0, image_dimension - tile_size + 1, stride)
    )

    final_position = image_dimension - tile_size

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def _generate_tiles(
    image: Image.Image,
    tile_size: int,
    stride: int,
) -> list[dict]:
    """
    Split an image into overlapping square tiles.

    Smaller edge regions are padded to tile_size.
    Each tile retains its original top-left coordinates.
    """

    image_width, image_height = image.size

    x_positions = _get_tile_positions(
        image_width, tile_size, stride
    )

    y_positions = _get_tile_positions(
        image_height, tile_size, stride
    )

    tiles = []

    for y in y_positions:
        for x in x_positions:

            right = min(x + tile_size, image_width)
            bottom = min(y + tile_size, image_height)

            crop = image.crop((x, y, right, bottom))

            if crop.size != (tile_size, tile_size):
                padded = Image.new(
                    "RGB",
                    (tile_size, tile_size),
                    (114, 114, 114),
                )
                padded.paste(crop, (0, 0))
                crop = padded

            tiles.append({
                "image": crop,
                "x": x,
                "y": y,
            })

    return tiles


def _translate_detections(
    detections: list[Detection],
    offset_x: int,
    offset_y: int,
    image_width: int,
    image_height: int,
) -> list[Detection]:
    """
    Convert tile-local bounding boxes into original-image
    coordinates and clip them to image boundaries.
    """

    translated = []

    for detection in detections:
        x1, y1, x2, y2 = detection.bbox

        x1 = max(0, min(x1 + offset_x, image_width))
        y1 = max(0, min(y1 + offset_y, image_height))
        x2 = max(0, min(x2 + offset_x, image_width))
        y2 = max(0, min(y2 + offset_y, image_height))

        if x2 <= x1 or y2 <= y1:
            continue

        translated.append(
            Detection(
                class_id=detection.class_id,
                class_name=detection.class_name,
                confidence=detection.confidence,
                bbox=[x1, y1, x2, y2],
            )
        )

    return translated


def run_image_inference(
    image,
    model_id: str = "yolo26s_v5",
    image_size: int = DEFAULT_IMAGE_SIZE,
    device: str = DEFAULT_DEVICE,
    tile_size: int = DEFAULT_TILE_SIZE,
    tile_stride: int = DEFAULT_TILE_STRIDE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    merge_iou: float = DEFAULT_NMS_IOU,
) -> dict:
    """
    Perform tiled object detection on a full-resolution image.

    Returns:
        {
            "metadata": InferenceResponse,
            "annotated_image": RGB numpy array
        }
    """

    # Validate configuration
    if tile_size <= 0:
        raise ValueError("tile_size must be positive.")

    if tile_stride <= 0 or tile_stride > tile_size:
        raise ValueError(
            "tile_stride must be between 1 and tile_size."
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    # Load selected model
    config = get_model_config(model_id)
    model = load_model(model_id)

    # Prepare original image
    processed_image = prepare_image(image)

    image_width, image_height = processed_image.size

    # Generate tiles
    start_time = perf_counter()

    tiles = _generate_tiles(
        image=processed_image,
        tile_size=tile_size,
        stride=tile_stride,
    )

    thresholds = config["thresholds"]

    # Use the lowest threshold so that class-specific filtering
    # can happen correctly in the postprocessor.
    inference_conf = min(thresholds.values())

    all_detections = []

    # Process tiles in batches
    for start in range(0, len(tiles), batch_size):

        batch = tiles[start:start + batch_size]

        tile_images = [
            tile["image"]
            for tile in batch
        ]

        results = model.predict(
            source=tile_images,
            imgsz=image_size,
            conf=inference_conf,
            iou=DEFAULT_NMS_IOU,
            device=device,
            verbose=False,
            batch=batch_size,
        )

        # Each result corresponds to one tile.
        for tile, result in zip(batch, results):

            tile_detections = extract_detections(
                result=result,
                thresholds=thresholds,
            )

            translated = _translate_detections(
                detections=tile_detections,
                offset_x=tile["x"],
                offset_y=tile["y"],
                image_width=image_width,
                image_height=image_height,
            )

            all_detections.extend(translated)

    # Merge duplicate detections from overlapping tiles
    final_detections = apply_class_aware_nms(
        detections=all_detections,
        iou_threshold=merge_iou,
    )

    inference_time_ms = (
        perf_counter() - start_time
    ) * 1000

    # Calculate class counts
    class_counts = {
        class_name: 0
        for class_name in CLASS_NAMES.values()
    }

    for detection in final_detections:
        class_counts[detection.class_name] += 1

    # Annotate original full-resolution image
    annotated_image = annotate_image(
        processed_image,
        final_detections,
    )

    metadata = InferenceResponse(
        model_id=model_id,
        model_name=config.get("name", model_id),
        image_width=image_width,
        image_height=image_height,
        inference_time_ms=inference_time_ms,
        total_detections=len(final_detections),
        class_counts=class_counts,
        detections=final_detections,
        tiles_processed=len(tiles),
    )

    return {
        "metadata": metadata,
        "annotated_image": annotated_image,
    }
