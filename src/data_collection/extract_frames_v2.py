import cv2
import re
from pathlib import Path

# Project root (three levels above this script)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = PROJECT_ROOT / "data" / "raw" / "videos" / "inspection_footage.mp4"

OUTPUT_ROOT = PROJECT_ROOT / "data" / "extracted" / "frames"

VIDEO_NAME = "inspection_v2"

START_TIME = "00:00:00"
END_TIME = "00:00:43.50"

EXTRACTION_FPS = 6
JPEG_QUALITY = 95

# =====================================================


def time_to_seconds(value: str) -> float:
    """
    Accept:
        HH:MM:SS
        HH:MM:SS.ms
        MM:SS
        Seconds
    """

    parts = value.strip().split(":")

    if len(parts) == 3:
        hours, minutes, seconds = map(float, parts)
        return hours * 3600 + minutes * 60 + seconds

    elif len(parts) == 2:
        minutes, seconds = map(float, parts)
        return minutes * 60 + seconds

    elif len(parts) == 1:
        return float(parts[0])

    raise ValueError(f"Invalid time format: {value}")


def safe_name(name: str) -> str:
    """Remove invalid Windows filename characters."""

    return re.sub(r'[<>:"/\\|?*]', "_", name).strip()


def format_timestamp(seconds: float) -> str:
    """Convert seconds into a filename-friendly timestamp."""

    milliseconds = int(round(seconds * 1000))

    hours = milliseconds // 3600000
    minutes = (milliseconds % 3600000) // 60000
    secs = (milliseconds % 60000) // 1000
    ms = milliseconds % 1000

    return f"{hours:02d}-{minutes:02d}-{secs:02d}-{ms:03d}"


def extract_frames():

    print("\n========== VIDEO FRAME EXTRACTOR ==========\n")

    # -------------------------------------------------
    # 1. Validate configuration
    # -------------------------------------------------

    if not VIDEO_PATH.is_file():
        print(f"ERROR: Video not found: {VIDEO_PATH}")
        return

    if EXTRACTION_FPS <= 0:
        print("ERROR: EXTRACTION_FPS must be greater than zero.")
        return

    if JPEG_QUALITY < 0 or JPEG_QUALITY > 100:
        print("ERROR: JPEG_QUALITY must be between 0 and 100.")
        return

    start_seconds = time_to_seconds(START_TIME)
    end_seconds = time_to_seconds(END_TIME)

    if start_seconds < 0 or end_seconds <= start_seconds:
        print("ERROR: Invalid start/end time.")
        return

    # -------------------------------------------------
    # 2. Open video
    # -------------------------------------------------

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("ERROR: Unable to open video.")
        return

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if source_fps <= 0 or total_frames <= 0:
        print("ERROR: Unable to read video properties.")
        cap.release()
        return

    duration = total_frames / source_fps

    if end_seconds > duration:
        print(
            f"ERROR: End time ({end_seconds:.2f}s) exceeds "
            f"video duration ({duration:.2f}s)."
        )
        cap.release()
        return

    actual_fps = min(EXTRACTION_FPS, source_fps)

    interval = 1.0 / actual_fps

    # -------------------------------------------------
    # 3. Prepare output directory
    # -------------------------------------------------

    folder_name = safe_name(VIDEO_NAME)

    output_dir = OUTPUT_ROOT / folder_name

    output_dir.mkdir(parents=True, exist_ok=True)

    # Prevent accidentally mixing frames from previous runs
    existing_images = list(output_dir.glob("*.jpg"))

    if existing_images:
        print("ERROR: Output directory already contains JPG files.")
        print(f"Directory: {output_dir}")
        print("Choose a new VIDEO_NAME or empty the folder first.")
        cap.release()
        return

    # -------------------------------------------------
    # 4. Print configuration
    # -------------------------------------------------

    print(f"Video             : {VIDEO_PATH.name}")
    print(f"Source FPS       : {source_fps:.2f}")
    print(f"Video Duration   : {duration:.2f} seconds")
    print(f"Start Time       : {START_TIME}")
    print(f"End Time         : {END_TIME}")
    print(f"Extraction FPS   : {actual_fps:.2f}")
    print(f"Sampling Interval: {interval:.4f} seconds")
    print(f"Output Directory : {output_dir}")

    expected_count = int(
        (end_seconds - start_seconds) * actual_fps
    ) + 1

    print(f"Expected Frames  : ~{expected_count}")

    # -------------------------------------------------
    # 5. Seek to starting position
    # -------------------------------------------------

    start_frame = int(start_seconds * source_fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    next_capture_time = start_seconds

    saved_count = 0
    frame_index = start_frame

    # -------------------------------------------------
    # 6. Extract frames
    # -------------------------------------------------

    print("\nExtracting frames...\n")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        timestamp = frame_index / source_fps

        # Stop once the end time is reached
        if timestamp > end_seconds:
            break

        # Save when we reach the next sampling time
        if timestamp >= next_capture_time:

            timestamp_label = format_timestamp(timestamp)

            filename = (
                f"{folder_name}_"
                f"{saved_count:04d}_"
                f"{timestamp_label}.jpg"
            )

            save_path = output_dir / filename

            success = cv2.imwrite(
                str(save_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            if success:

                saved_count += 1

                # Advance to the next sampling time
                next_capture_time += interval

                # If source FPS is too low, skip missed targets
                while next_capture_time <= timestamp:
                    next_capture_time += interval

                if saved_count % 50 == 0:
                    print(f"Saved {saved_count} frames...")

        frame_index += 1

    # -------------------------------------------------
    # 7. Release resources
    # -------------------------------------------------

    cap.release()

    # -------------------------------------------------
    # 8. Final summary
    # -------------------------------------------------

    print("\n========== EXTRACTION COMPLETED ==========")

    print(f"Video             : {VIDEO_PATH.name}")
    print(f"Source FPS        : {source_fps:.2f}")
    print(f"Extraction FPS    : {actual_fps:.2f}")
    print(f"Duration Extracted: {end_seconds - start_seconds:.2f}s")
    print(f"Total Images      : {saved_count}")
    print(f"Output Directory  : {output_dir}")

    if saved_count > 0:

        effective_fps = (
            saved_count / (end_seconds - start_seconds)
        )

        print(f"Effective FPS     : {effective_fps:.2f}")

    print("=========================================")


if __name__ == "__main__":
    extract_frames()
