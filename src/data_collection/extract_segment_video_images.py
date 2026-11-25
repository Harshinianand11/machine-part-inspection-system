
import cv2
import os
import re
from pathlib import Path


# =====================================================
#                 USER CONFIGURATION
# =====================================================

video_path = r"D:\QC_Task\part5.mp4"

output_path = r"D:\QC_Task\image"

#folder name
video_name = "qc_task"

start_time = "00:00:00"

end_time = "00:00:50.10"

extraction_fps = 2 

# =====================================================


def time_to_seconds(value):
    """Convert HH:MM:SS, MM:SS or seconds into seconds."""

    parts = value.strip().split(":")

    if len(parts) == 3:
        h, m, s = map(float, parts)
        return h * 3600 + m * 60 + s

    elif len(parts) == 2:
        m, s = map(float, parts)
        return m * 60 + s

    elif len(parts) == 1:
        return float(parts[0])

    raise ValueError("Invalid time format")


def safe_name(name):
    """Remove invalid folder/file characters."""

    return re.sub(r'[<>:"/\\|?*]', "_", name).strip()


def extract_frames():

    print("\n========== PRODUCTION VIDEO FRAME EXTRACTOR ==========\n")

    # 1. Validate inputs
    if not os.path.isfile(video_path):
        print("ERROR: Video file not found!")
        return

    if extraction_fps <= 0:
        print("ERROR: FPS must be greater than zero.")
        return

    start_seconds = time_to_seconds(start_time)
    end_seconds = time_to_seconds(end_time)

    if start_seconds < 0 or end_seconds <= start_seconds:
        print("ERROR: Invalid start/end time.")
        return

    # 2. Open video
    cap = cv2.VideoCapture(video_path)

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
        print(f"ERROR: Video duration is only {duration:.2f} seconds.")
        cap.release()
        return

    # 3. Limit extraction FPS to source FPS
    actual_fps = min(extraction_fps, source_fps)

    if extraction_fps > source_fps:
        print(f"Source video supports only {source_fps:.2f} FPS.")
        print(f"Using {actual_fps:.2f} FPS instead.")

    # 4. Create output folder automatically
    folder_name = safe_name(video_name)

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Video Name      :", video_name)
    print("Start Time      :", start_time)
    print("End Time        :", end_time)
    print("Source FPS      :", source_fps)
    print("Extraction FPS  :", actual_fps)
    print("Output Folder   :", output_dir)

    # 5. Seek to process start time
    start_frame = int(start_seconds * source_fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_index = start_frame
    next_capture_time = start_seconds
    interval = 1.0 / actual_fps

    saved_count = 0

    print("\nExtracting frames...\n")

    # 6. Extract frames
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        timestamp = frame_index / source_fps

        if timestamp > end_seconds:
            break

        # Save frames at the configured extraction FPS
        if timestamp >= next_capture_time - (0.5 / source_fps):

            timestamp_ms = int(round(timestamp * 1000))

            hours = timestamp_ms // 3600000
            minutes = (timestamp_ms % 3600000) // 60000
            seconds = (timestamp_ms % 60000) // 1000
            milliseconds = timestamp_ms % 1000

            timestamp_label = (
                f"{hours:02d}-{minutes:02d}-"
                f"{seconds:02d}-{milliseconds:03d}"
            )

            filename = (
                f"{folder_name}_{timestamp_label}.jpg"
            )

            save_path = output_dir / filename

            success = cv2.imwrite(
                str(save_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95]
            )

            if success:
                saved_count += 1

            while next_capture_time <= timestamp + (0.5 / source_fps):
                next_capture_time += interval

        frame_index += 1

    # 7. Release resources
    cap.release()

    print("\n========== EXTRACTION COMPLETED ==========")
    print("Video Name       :", video_name)
    print("Source FPS       :", source_fps)
    print("Extraction FPS   :", actual_fps)
    print("Start Time       :", start_time)
    print("End Time         :", end_time)
    print("Total Images     :", saved_count)
    print("Saved Location   :", output_dir)
    print("===========================================")


if __name__ == "__main__":
    extract_frames()
