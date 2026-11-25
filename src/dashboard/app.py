
import sys
import hashlib
import tempfile
import uuid

from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

# =========================================================
# PROJECT CONFIGURATION
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT_DIR / "outputs"
IMAGE_OUTPUT_DIR = OUTPUT_DIR / "images"
VIDEO_OUTPUT_DIR = OUTPUT_DIR / "videos"

IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference.detection_engine import run_image_inference
from src.video.video_processor import process_video


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Machine Part Inspection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# MODEL CONFIGURATION
# =========================================================

AVAILABLE_MODELS = {
    "YOLO26s V5 (Recommended)": "yolo26s_v5",
    "YOLO26s V4": "yolo26s_v4",
    "YOLOv8n Fine-tuned": "yolov8n_finetuned",
    "YOLOv8n Pre-Hard-Negative": "yolov8n_pre_hardneg",
}


# =========================================================
# SESSION STATE
# =========================================================

if "inference_result" not in st.session_state:
    st.session_state.inference_result = None

if "result_signature" not in st.session_state:
    st.session_state.result_signature = None

if "video_result" not in st.session_state:
    st.session_state.video_result = None

if "video_signature" not in st.session_state:
    st.session_state.video_signature = None


# =========================================================
# HEADER
# =========================================================

st.title("🔍 Machine Part Inspection System")

st.markdown(
    """
    Upload an image or video of a machine part to identify potential
    **scratches** and **dents** using trained YOLO models.

    The system uses overlapping tiled inference to preserve
    image details and detect small defects.
    """
)

st.divider()


# =========================================================
# SIDEBAR - INFERENCE CONFIGURATION
# =========================================================

with st.sidebar:

    st.header("⚙️ Configuration")

    st.subheader("Model Selection")

    selected_model_name = st.selectbox(
        "Choose detection model",
        options=list(AVAILABLE_MODELS.keys()),
        index=0,
    )

    selected_model_id = AVAILABLE_MODELS[selected_model_name]

    st.divider()

    st.subheader("Inference Settings")

    tile_size = 640
    tile_stride = 512

    st.caption(f"Tile size: {tile_size} × {tile_size}")
    st.caption(f"Tile stride: {tile_stride} pixels")
    st.caption("Overlap: 128 pixels")

    batch_size = st.select_slider(
        "Inference batch size",
        options=[1, 2, 4, 8, 16],
        value=8,
        help=(
            "Higher batch sizes may improve throughput "
            "but require more memory."
        ),
    )

    merge_iou = st.slider(
        "Duplicate merging IoU",
        min_value=0.20,
        max_value=0.80,
        value=0.45,
        step=0.05,
        help=(
            "Lower values suppress more overlapping detections. "
            "Higher values retain more overlapping boxes."
        ),
    )

    st.divider()

    st.subheader("Detection Classes")

    st.markdown(
        """
        - 🔴 **Scratch**
        - 🟠 **Dent**
        """
    )

    st.caption("Inference device: CPU")


# =========================================================
# IMAGE INSPECTION
# =========================================================

st.header("🖼️ Image Inspection")

uploaded_file = st.file_uploader(
    "Upload a machine part image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload a high-resolution image for defect inspection.",
    key="image_uploader",
)


if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    try:

        original_image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

    except Exception as error:

        st.error(f"Unable to read uploaded image: {error}")
        st.stop()

    image_width, image_height = original_image.size

    # Prevent displaying stale inference results
    signature_data = (
        hashlib.sha256(image_bytes).hexdigest()
        + selected_model_id
        + str(batch_size)
        + str(merge_iou)
    )

    st.markdown(
        f"""
        **File:** {uploaded_file.name}

        **Resolution:** {image_width} × {image_height}
        """
    )

    image_col1, image_col2 = st.columns(2)

    with image_col1:

        st.subheader("Original Image")

        st.image(
            original_image,
            use_container_width=True,
        )

    with image_col2:

        st.subheader("Inspection Preview")

        if (
            st.session_state.inference_result is not None
            and st.session_state.result_signature == signature_data
        ):

            st.image(
                st.session_state.inference_result["annotated_image"],
                use_container_width=True,
            )

        else:

            st.info(
                "Run inspection to view the annotated image."
            )

    st.divider()

    # -----------------------------------------------------
    # RUN IMAGE INFERENCE
    # -----------------------------------------------------

    run_button = st.button(
        "🚀 Run Defect Inspection",
        type="primary",
        use_container_width=True,
        key="run_image_inference",
    )

    if run_button:

        st.session_state.inference_result = None
        st.session_state.result_signature = None

        try:

            with st.spinner(
                "Analyzing image using tiled inference. "
                "This may take some time..."
            ):

                result = run_image_inference(
                    image=original_image,
                    model_id=selected_model_id,
                    image_size=640,
                    device="cpu",
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                    batch_size=batch_size,
                    merge_iou=merge_iou,
                )

            st.session_state.inference_result = result
            st.session_state.result_signature = signature_data

            st.success(
                "Image inspection completed successfully!"
            )

        except Exception as error:

            st.error("Image inspection failed.")
            st.exception(error)

    # -----------------------------------------------------
    # DISPLAY IMAGE RESULTS
    # -----------------------------------------------------

    result = st.session_state.inference_result

    if (
        result is not None
        and st.session_state.result_signature == signature_data
    ):

        metadata = result["metadata"]
        annotated_image = result["annotated_image"]

        st.divider()

        st.header("Image Inspection Results")

        # Metrics
        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Total Defects",
            metadata.total_detections,
        )

        metric2.metric(
            "Scratches",
            metadata.class_counts.get("scratch", 0),
        )

        metric3.metric(
            "Dents",
            metadata.class_counts.get("dent", 0),
        )

        metric4.metric(
            "Inference Time",
            f"{metadata.inference_time_ms / 1000:.2f} sec",
        )

        # Additional metadata
        info1, info2, info3 = st.columns(3)

        info1.info(f"**Model:** {metadata.model_name}")

        info2.info(
            f"**Tiles processed:** {metadata.tiles_processed}"
        )

        info3.info(
            f"**Image size:** "
            f"{metadata.image_width} × {metadata.image_height}"
        )

        # Annotated image
        st.subheader("Annotated Inspection Image")

        st.image(
            annotated_image,
            use_container_width=True,
        )

        # Download annotated image
        annotated_pil = Image.fromarray(annotated_image)

        image_buffer = BytesIO()

        annotated_pil.save(
            image_buffer,
            format="PNG",
        )

        st.download_button(
            label="⬇️ Download Annotated Image",
            data=image_buffer.getvalue(),
            file_name="machine_part_inspection_result.png",
            mime="image/png",
            use_container_width=True,
        )

        st.divider()

        # Detection details
        st.subheader("Individual Detection Details")

        if metadata.detections:

            detection_rows = []

            for index, detection in enumerate(
                metadata.detections,
                start=1,
            ):

                x1, y1, x2, y2 = detection.bbox

                detection_rows.append({
                    "ID": index,
                    "Defect": detection.class_name,
                    "Confidence": round(
                        detection.confidence * 100, 2
                    ),
                    "X1": round(x1, 2),
                    "Y1": round(y1, 2),
                    "X2": round(x2, 2),
                    "Y2": round(y2, 2),
                    "Width": round(x2 - x1, 2),
                    "Height": round(y2 - y1, 2),
                })

            st.dataframe(
                detection_rows,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.warning(
                "No defects were detected in this image."
            )

else:

    st.info(
        "Upload an image to begin machine-part defect inspection."
    )


# =========================================================
# VIDEO INSPECTION
# =========================================================

st.divider()

st.header("🎥 Video Inspection")

st.markdown(
    """
    Upload a machine-part video to inspect selected frames
    for scratches and dents. Each inspected frame uses the
    same overlapping tiled inference pipeline as image inspection.
    """
)

uploaded_video = st.file_uploader(
    "Upload a machine-part video",
    type=["mp4", "avi", "mov", "mkv"],
    help="For testing, use a short video first.",
    key="video_uploader",
)


if uploaded_video is not None:

    video_bytes = uploaded_video.getvalue()

    video_signature = (
        hashlib.sha256(video_bytes).hexdigest()
        + selected_model_id
    )

    st.write(f"**Video:** {uploaded_video.name}")

    # -----------------------------------------------------
    # VIDEO PROCESSING SETTINGS
    # -----------------------------------------------------

    st.subheader("Video Processing Settings")

    video_col1, video_col2 = st.columns(2)

    with video_col1:

        frame_interval = st.select_slider(
            "Frame inspection interval",
            options=[1, 5, 10, 15, 30, 60],
            value=30,
            help=(
                "Inspect every Nth frame. "
                "For example, 30 means inspect frames "
                "0, 30, 60, and so on."
            ),
        )

    with video_col2:

        video_batch_size = st.select_slider(
            "Tile inference batch size",
            options=[1, 2, 4, 8, 16],
            value=batch_size,
        )

    st.caption(
        "Output retains the original FPS and resolution. "
        "Frames not inspected are copied unchanged. "
        "Audio is not preserved."
    )

    video_signature += (
        str(frame_interval)
        + str(video_batch_size)
        + str(merge_iou)
    )

    # -----------------------------------------------------
    # PROCESS VIDEO BUTTON
    # -----------------------------------------------------

    process_video_button = st.button(
        "🚀 Process Video",
        type="primary",
        use_container_width=True,
        key="process_video_button",
    )

    if process_video_button:

        st.session_state.video_result = None
        st.session_state.video_signature = None

        input_temp_path = None

        output_directory = ROOT_DIR / "outputs" / "videos"

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_directory
            / f"{uuid.uuid4().hex}_annotated.mp4"
        )

        try:

            # Save uploaded video temporarily
            suffix = (
                Path(uploaded_video.name).suffix
                or ".mp4"
            )

            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False,
            ) as temp_file:

                temp_file.write(video_bytes)

                input_temp_path = Path(temp_file.name)

            st.info(
                "Video processing started. Processing time "
                "depends on video duration, frame interval "
                "and image resolution."
            )

            progress_bar = st.progress(
                0,
                text="Preparing video...",
            )

            def update_video_progress(
                frames_read: int,
                total_frames: int,
            ):

                if total_frames > 0:

                    progress = min(
                        frames_read / total_frames,
                        1.0,
                    )

                    progress_bar.progress(
                        progress,
                        text=(
                            f"Processing video: "
                            f"{frames_read}/{total_frames} frames"
                        ),
                    )

            # Run video inference
            result = process_video(
                input_path=input_temp_path,
                output_path=output_path,
                model_id=selected_model_id,
                frame_interval=frame_interval,
                batch_size=video_batch_size,
                merge_iou=merge_iou,
                progress_callback=update_video_progress,
            )

            progress_bar.progress(
                1.0,
                text="Video processing completed!",
            )

            st.session_state.video_result = result

            st.session_state.video_signature = (
                video_signature
            )

            st.success(
                "Video inspection completed successfully!"
            )

        except Exception as error:

            st.error("Video processing failed.")
            st.exception(error)

            if output_path.exists():
                output_path.unlink()

        finally:

            if (
                input_temp_path is not None
                and input_temp_path.exists()
            ):

                input_temp_path.unlink()

    # -----------------------------------------------------
    # DISPLAY VIDEO RESULTS
    # -----------------------------------------------------

    result = st.session_state.video_result

    if (
        result is not None
        and st.session_state.video_signature == video_signature
    ):

        output_path = Path(result["output_path"])

        if not output_path.exists():

            st.error(
                "The generated video file could not be found. "
                "Please process the video again."
            )

        else:

            st.divider()

            st.subheader("Video Inspection Results")

            # -------------------------------------------------
            # METRICS
            # -------------------------------------------------

            metric1, metric2, metric3, metric4 = st.columns(4)

            metric1.metric(
                "Total Detections",
                result["total_detections"],
            )

            metric2.metric(
                "Scratches",
                result["class_counts"]["scratch"],
            )

            metric3.metric(
                "Dents",
                result["class_counts"]["dent"],
            )

            metric4.metric(
                "Inspected Frames",
                result["processed_frames"],
            )

            # -------------------------------------------------
            # VIDEO METADATA
            # -------------------------------------------------

            info1, info2, info3 = st.columns(3)

            info1.info(
                f"**Resolution:** "
                f"{result['width']} × {result['height']}"
            )

            info2.info(
                f"**Original FPS:** {result['fps']}"
            )

            info3.info(
                f"**Duration:** "
                f"{result['duration_seconds']:.2f} sec"
            )

            st.write(
                f"**Frames read:** {result['total_frames']}"
            )

            st.write(
                f"**Frame inspection interval:** "
                f"Every {result['frame_interval']} frames"
            )

            st.write(
                f"**Processing time:** "
                f"{result['processing_time_seconds']:.2f} seconds"
            )

            st.divider()

            # -------------------------------------------------
            # ORIGINAL VS ANNOTATED VIDEO
            # -------------------------------------------------

            st.subheader("Video Comparison")

            original_mime = (
                uploaded_video.type or "video/mp4"
            )

            annotated_video_bytes = output_path.read_bytes()

            video_col1, video_col2 = st.columns(
                2,
                gap="large",
            )

            with video_col1:

                st.markdown("### Original Video")

                st.video(
                    video_bytes,
                    format=original_mime,
                )

            with video_col2:

                st.markdown("### Annotated Video")

                st.video(
                    annotated_video_bytes,
                    format="video/mp4",
                )

            # -------------------------------------------------
            # DOWNLOAD ANNOTATED VIDEO
            # -------------------------------------------------

            st.download_button(
                label="⬇️ Download Annotated Video",
                data=annotated_video_bytes,
                file_name="machine_part_inspection_video.mp4",
                mime="video/mp4",
                use_container_width=True,
                key="download_video_button",
            )

            st.caption(
                "Note: Detection totals count frame-level "
                "predictions. They do not represent unique "
                "physical defects."
            )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Machine Part Inspection System | "
    "YOLO-based Scratch and Dent Detection"
)
