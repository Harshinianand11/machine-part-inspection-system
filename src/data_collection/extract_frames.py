import cv2
import csv
import argparse
from pathlib import Path


def extract_frames(
    video_path: str,
    output_dir: str,
    extraction_fps: float = 2.0,
    image_format: str = "jpg",
    jpeg_quality: int = 95
):
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = total_frames / original_fps if original_fps > 0 else 0

    print("\n========== VIDEO INFORMATION ==========")
    print(f"Video             : {video_path.name}")
    print(f"Original FPS      : {original_fps:.2f}")
    print(f"Total frames      : {total_frames}")
    print(f"Resolution        : {width} x {height}")
    print(f"Duration          : {duration:.2f} seconds")
    print(f"Extraction FPS    : {extraction_fps}")
    print("=====================================\n")

    if original_fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS.")

    if extraction_fps <= 0:
        cap.release()
        raise ValueError("Extraction FPS must be positive.")

    # Interval between extracted frames
    interval = 1.0 / extraction_fps

    next_sample_time = 0.0
    frame_index = 0
    extracted_count = 0

    metadata_path = output_dir / "frame_metadata.csv"

    image_format = image_format.lower().strip(".")

    if image_format not in {"jpg", "png"}:
        cap.release()
        raise ValueError("Supported formats: jpg, png")

    with open(metadata_path, "w", newline="", encoding="utf-8") as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "image_name",
            "frame_index",
            "timestamp_seconds",
            "timestamp",
            "width",
            "height",
            "video_source"
        ])

        while True:

            success, frame = cap.read()

            if not success:
                break

            # Actual timestamp based on frame index
            timestamp_seconds = frame_index / original_fps

            # Extract when the current frame reaches
            # the next scheduled sampling timestamp
            if timestamp_seconds + 1e-9 >= next_sample_time:

                timestamp_ms = int(round(timestamp_seconds * 1000))

                image_name = (
                    f"frame_{extracted_count:04d}_"
                    f"{timestamp_ms:06d}ms.{image_format}"
                )

                image_path = output_dir / image_name

                # Preserve the original frame dimensions.
                # JPEG uses high quality; PNG is lossless.
                if image_format == "jpg":
                    success_write = cv2.imwrite(
                        str(image_path),
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
                    )
                else:
                    success_write = cv2.imwrite(
                        str(image_path),
                        frame,
                        [cv2.IMWRITE_PNG_COMPRESSION, 3]
                    )

                if not success_write:
                    raise RuntimeError(
                        f"Failed to save frame: {image_path}"
                    )

                timestamp = (
                    f"{int(timestamp_seconds // 60):02d}:"
                    f"{timestamp_seconds % 60:06.3f}"
                )

                writer.writerow([
                    image_name,
                    frame_index,
                    round(timestamp_seconds, 3),
                    timestamp,
                    width,
                    height,
                    video_path.name
                ])

                extracted_count += 1

                # Schedule the next extraction time
                next_sample_time += interval

            frame_index += 1

    cap.release()

    print("\n========== EXTRACTION COMPLETE ==========")
    print(f"Frames extracted : {extracted_count}")
    print(f"Frames saved to : {output_dir.resolve()}")
    print(f"Metadata CSV    : {metadata_path.resolve()}")
    print("=======================================\n")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Extract video frames at a specified FPS."
    )

    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to the input video"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/extracted/frames",
        help="Output directory"
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Frame extraction rate"
    )

    parser.add_argument(
        "--format",
        type=str,
        choices=["jpg", "png"],
        default="jpg",
        help="Image format"
    )

    parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="JPEG quality (1-100)"
    )

    args = parser.parse_args()

    extract_frames(
        video_path=args.video,
        output_dir=args.output,
        extraction_fps=args.fps,
        image_format=args.format,
        jpeg_quality=args.quality
    )
