# Machine Part Defect Inspection

An AI-powered machine part inspection application that detects surface defects such as **scratches** and **dents** using YOLO object detection.

The application supports image-based and video-based inference through an interactive Streamlit dashboard.

## Features

- Image-based defect detection
- Video-based defect detection
- Detection of scratches and dents
- Multiple trained model checkpoints
- Large image inference using tiled inference
- Confidence scores and bounding-box visualization
- Detection statistics
- Annotated image download
- Annotated video download
- Configurable frame sampling for video processing

## Tech Stack

- Python
- YOLO (Ultralytics)
- PyTorch
- OpenCV
- Streamlit
- Pillow
- NumPy

## Project Structure

```text
machine-part-inspection/
├── models/
├── src/
│   ├── inference/
│   ├── video/
│   └── dashboard/
├── outputs/
├── requirements.txt
├── README.md
└── .gitignore
```

## Prerequisites

- Windows 10/11
- Python 3.12
- Git
- Minimum 8 GB RAM recommended
- CPU supported (GPU is optional)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/machine-part-inspection.git
cd machine-part-inspection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install PyTorch CPU

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 5. Install project dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

From the project root:

```bash
python -m streamlit run src/dashboard/app.py
```

The dashboard will open in your browser.

If it doesn't open automatically, visit:

```text
http://localhost:8501
```

## Usage

### Image Inspection

1. Open the dashboard.
2. Select the desired trained model.
3. Upload an image.
4. Configure inference parameters if required.
5. Run inference.
6. View the detected defects and annotated image.
7. Download the annotated result.

### Video Inspection

1. Navigate to the video inspection section.
2. Upload a supported video file.
3. Select the model.
4. Configure frame sampling interval.
5. Start processing.
6. View the original and annotated videos.
7. Download the annotated video.

## Defect Classes

| Class ID | Defect |
|---|---|
| 0 | Scratch |
| 1 | Dent |

## Notes

- Inference is performed locally on the machine.
- CPU inference is supported.
- GPU acceleration is optional.
- Video processing can be slow on CPU, particularly with high-resolution videos and frequent frame sampling.
- The output video does not preserve the original audio.
- Video detections represent detections on processed frames, not unique physical defects.
- No training dataset is required to run the application.

## Disclaimer

The model is intended for demonstration and experimental inspection purposes. Detection performance depends on image quality, lighting conditions, camera positioning, and the trained model's capabilities.
