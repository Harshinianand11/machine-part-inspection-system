from PIL import Image
import numpy as np


SUPPORTED_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
    "BMP",
}


def prepare_image(image) -> Image.Image:
    """
    Accepts a PIL image, image path, or RGB NumPy array.
    Returns a validated RGB PIL image.
    """

    if isinstance(image, Image.Image):
        processed = image.copy()

    elif isinstance(image, np.ndarray):
        processed = Image.fromarray(image)

    elif isinstance(image, str):
        processed = Image.open(image)

    else:
        raise TypeError(
            f"Unsupported image input type: {type(image)}"
        )

    if processed.format is not None:
        if processed.format.upper() not in SUPPORTED_FORMATS:
            raise ValueError("Unsupported image format.")

    if processed.width <= 0 or processed.height <= 0:
        raise ValueError("Invalid image dimensions.")

    processed = processed.convert("RGB")

    return processed
