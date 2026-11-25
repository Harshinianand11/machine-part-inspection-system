from pathlib import Path
import cv2

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VIDEO_DIR = PROJECT_ROOT / "data" / "raw" / "videos"

TRIM_DURATION_SECONDS = 15

# ============================================================
# SELECT VIDEO
# ============================================================

video_files = [
    file
    for file in VIDEO_DIR.iterdir()
    if file.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]
]

if not video_files:
    raise FileNotFoundError(
        f"No video files found in {VIDEO_DIR}"
    )

print("\nAvailable videos:")

for index, video in enumerate(video_files, start=1):
    print(f"{index}. {video.name}")

selection = int(input("\nSelect video number: "))

if selection < 1 or selection > len(video_files):
    raise ValueError("Invalid video selection.")

input_video = video_files[selection - 1]

output_video = input_video.with_name(
    f"{input_video.stem}_first15sec.mp4"
)

# ============================================================
# VIDEO PROCESSING
# ============================================================

cap = cv2.VideoCapture(str(input_video))

if not cap.isOpened():
    raise RuntimeError(f"Unable to open video: {input_video}")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

duration = total_frames / fps if fps > 0 else 0

frames_to_process = min(
    int(TRIM_DURATION_SECONDS * fps),
    total_frames,
)

print("\nVideo information:")
print(f"Resolution       : {width} x {height}")
print(f"FPS              : {fps:.2f}")
print(f"Original duration : {duration:.2f} seconds")
print(f"Frames to extract : {frames_to_process}")

# ============================================================
# OUTPUT WRITER
# ============================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(output_video),
    fourcc,
    fps,
    (width, height),
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Unable to create output video.")

# ============================================================
# TRIM
# ============================================================

frame_count = 0

try:

    while frame_count < frames_to_process:

        ret, frame = cap.read()

        if not ret:
            break

        writer.write(frame)

        frame_count += 1

        if frame_count % int(fps) == 0:
            print(
                f"Processed "
                f"{frame_count / fps:.1f} seconds"
            )

finally:

    cap.release()
    writer.release()

# ============================================================
# RESULTS
# ============================================================

actual_duration = frame_count / fps if fps > 0 else 0

print("\nTrimming completed successfully!")

print(f"Input  : {input_video}")
print(f"Output : {output_video}")
print(f"Frames : {frame_count}")
print(f"Length : {actual_duration:.2f} seconds")
