from pathlib import Path
from time import perf_counter
from typing import Callable, Optional
import cv2
import numpy as np
from PIL import Image
from src.inference.detection_engine import run_image_inference


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    model_id: str = "yolo26s_v5",
    frame_interval: int = 30,
    batch_size: int = 8,
    merge_iou: float = 0.45,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """
    Process a video using sampled-frame tiled YOLO inference.

    Args:
        input_path:
            Path to the uploaded source video.

        output_path:
            Path where the annotated MP4 will be saved.

        model_id:
            Registered model identifier.

        frame_interval:
            Inspect every Nth frame. Frame zero is always inspected.
            Example: 30 means inspect frames 0, 30, 60, ...

        batch_size:
            Number of image tiles processed in one inference batch.

        merge_iou:
            IoU threshold used to suppress duplicate detections.

        progress_callback:
            Optional callback receiving (frames_read, total_frames).

    Returns:
        Dictionary containing output metadata and detection summary.

    Important:
        The output video retains the source FPS and dimensions.
        Frames not selected for inspection are copied unchanged.
        Audio is not retained because OpenCV VideoWriter is video-only.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input video not found: {input_path}"
        )

    if frame_interval < 1:
        raise ValueError("frame_interval must be at least 1.")

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    capture = cv2.VideoCapture(str(input_path))

    if not capture.isOpened():
        raise RuntimeError(
            "Unable to open the uploaded video. "
            "Check whether its format and codec are supported."
        )

    writer = None
    start_time = perf_counter()

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if fps <= 0:
            fps = 25.0

        if width <= 0 or height <= 0:
            raise RuntimeError(
                "Could not determine video dimensions."
            )

        duration_seconds = (
            total_frames / fps
            if total_frames > 0
            else 0
        )

        # MP4 output using MPEG-4 Part 2.
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height),
        )

        if not writer.isOpened():
            raise RuntimeError(
                "Unable to initialize the output video writer."
            )

        frame_index = 0
        processed_frames = 0
        total_detections = 0

        class_counts = {
            "scratch": 0,
            "dent": 0,
        }

        while True:

            success, frame = capture.read()

            if not success:
                break

            # Inspect only selected frames.
            if frame_index % frame_interval == 0:

                # OpenCV uses BGR; inference expects RGB.
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                pil_frame = Image.fromarray(rgb_frame)

                result = run_image_inference(
                    image=pil_frame,
                    model_id=model_id,
                    image_size=640,
                    device="cpu",
                    tile_size=640,
                    tile_stride=512,
                    batch_size=batch_size,
                    merge_iou=merge_iou,
                )

                metadata = result["metadata"]
                annotated_rgb = result["annotated_image"]

                # Convert annotated RGB image back to BGR.
                output_frame = cv2.cvtColor(
                    annotated_rgb,
                    cv2.COLOR_RGB2BGR,
                )

                processed_frames += 1
                total_detections += metadata.total_detections

                for class_name in class_counts:
                    class_counts[class_name] += (
                        metadata.class_counts.get(class_name, 0)
                    )

            else:
                # Preserve frames that were not inspected.
                output_frame = frame

            # Ensure consistent dimensions.
            if (
                output_frame.shape[1] != width
                or output_frame.shape[0] != height
            ):
                output_frame = cv2.resize(
                    output_frame,
                    (width, height),
                )

            writer.write(output_frame)

            frame_index += 1

            if progress_callback is not None:
                progress_callback(
                    frame_index,
                    total_frames,
                )

        if frame_index == 0:
            raise RuntimeError(
                "The uploaded video contains no readable frames."
            )

        if processed_frames == 0:
            raise RuntimeError(
                "No frames were selected for inference."
            )

        processing_time_seconds = (
            perf_counter() - start_time
        )

        return {
            "output_path": str(output_path),
            "model_id": model_id,
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "duration_seconds": round(
                duration_seconds, 2
            ),
            "total_frames": frame_index,
            "processed_frames": processed_frames,
            "frame_interval": frame_interval,
            "total_detections": total_detections,
            "class_counts": class_counts,
            "processing_time_seconds": round(
                processing_time_seconds, 2
            ),
        }

    except Exception:
        # Do not leave a partial output presented as a valid result.
        if output_path.exists():
            output_path.unlink()

        raise

    finally:
        capture.release()

        if writer is not None:
            writer.release()
