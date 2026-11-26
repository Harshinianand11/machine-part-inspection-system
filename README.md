# Machine Part Defect Inspection

An AI-powered inspection tool that detects surface defects on machine parts, specifically **scratches** and **dents**, using YOLO object detection. It runs through an interactive **Streamlit** dashboard that supports both image and video inspection, entirely on your local machine.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Usage](#usage)
- [Defect Classes](#defect-classes)
- [Troubleshooting](#troubleshooting)
- [Notes and Limitations](#notes-and-limitations)
- [Disclaimer](#disclaimer)
- [Acknowledgements](#acknowledgements)

---

## Overview

Manual visual inspection of machined or manufactured parts is slow and inconsistent. This project automates the first pass: upload an image or a video of a part, and the system draws bounding boxes around detected defects, shows a confidence score for each, and lets you download the annotated result.

Key ideas:

- **Detection model:** a YOLO (Ultralytics) model trained to recognise two defect classes.
- **Large image support:** high-resolution images are processed with tiled inference, so small defects are not lost when the image is downscaled.
- **Video support:** frames are sampled at a configurable interval and annotated, then reassembled into a downloadable video.
- **Local and private:** all inference runs on your own machine. No data is sent to any server.

---

## Features

- Image-based defect detection
- Video-based defect detection
- Detection of scratches and dents
- Selectable trained model checkpoints
- Tiled inference for large images
- Confidence scores and bounding-box visualisation
- Detection statistics summary
- Download of annotated images
- Download of annotated videos
- Configurable frame sampling for video processing

---

## Tech Stack

| Component        | Technology                |
| ---------------- | ------------------------- |
| Language         | Python                    |
| Object detection | YOLO (Ultralytics)        |
| Deep learning    | PyTorch                   |
| Image/video I/O  | OpenCV, Pillow            |
| Numerics         | NumPy                     |
| Web UI           | Streamlit                 |

---

## Project Structure

```
machine-part-inspection-system/
├── models/            # Trained YOLO model checkpoints
├── src/
│   ├── inference/     # Image and tiled-inference logic
│   ├── video/         # Video processing and frame sampling
│   └── dashboard/     # Streamlit app (app.py)
├── outputs/           # Generated annotated images and videos
├── requirements.txt   # Python dependencies
├── README.md
└── .gitignore
```

---

## Prerequisites

- Windows 10 or 11 (the steps below use PowerShell; Linux/macOS users can adapt the activation command)
- Python 3.12
- Git
- At least 8 GB RAM recommended
- A GPU is optional; CPU-only inference is supported

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Harshinianand11/machine-part-inspection-system.git
cd machine-part-inspection-system
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

> If PowerShell blocks the script, run
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
> and activate again.

### 4. Install PyTorch (CPU build)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

If you have an NVIDIA GPU, install the CUDA build from the [official PyTorch site](https://pytorch.org/get-started/locally/) instead.

### 5. Install project dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

From the project root, with the virtual environment activated:

```bash
python -m streamlit run src/dashboard/app.py
```

The dashboard opens automatically in your browser. If it does not, go to:

```
http://localhost:8501
```

To stop the app, press `Ctrl + C` in the terminal.

---

## Usage

### Image Inspection

1. Open the dashboard.
2. Select the trained model you want to use.
3. Upload an image of the machine part.
4. Adjust inference parameters (such as confidence threshold) if needed.
5. Run inference.
6. Review the detected defects, confidence scores, and annotated image.
7. Download the annotated result.

### Video Inspection

1. Go to the video inspection section.
2. Upload a supported video file.
3. Select the model.
4. Set the frame sampling interval (a larger interval is faster but may miss defects).
5. Start processing.
6. Compare the original and annotated videos.
7. Download the annotated video.

---

## Defect Classes

| Class ID | Defect  |
| -------- | ------- |
| 0        | Scratch |
| 1        | Dent    |

---

## Troubleshooting

| Problem | Fix |
| ------- | --- |
| `streamlit` is not recognised | Make sure the virtual environment is activated, and use `python -m streamlit run ...` |
| Model file not found | Check that the trained checkpoints are present in the `models/` folder |
| Video processing is very slow | Increase the frame sampling interval or use a lower-resolution video |
| Out-of-memory errors | Close other applications, or use smaller images/videos |
| Port 8501 already in use | Run with `--server.port 8502` |

---

## Notes and Limitations

- Inference runs locally; CPU inference works but is slower than GPU.
- Video processing can be slow on CPU, especially for high-resolution video or frequent frame sampling.
- The output video does not preserve the original audio.
- Video detections count defects per processed frame, not unique physical defects.
- No training dataset is needed to run the application.

---

## Disclaimer

This project is intended for demonstration and experimental inspection purposes. Detection quality depends on image quality, lighting, camera positioning, and the trained model's capabilities. It should not be used as the sole basis for safety-critical quality decisions.

---

## Acknowledgements

- Forked from [jagadeshwaranparthiban/machine-part-inspection-system](https://github.com/jagadeshwaranparthiban/machine-part-inspection-system)
- Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [PyTorch](https://pytorch.org/), [OpenCV](https://opencv.org/), and [Streamlit](https://streamlit.io/)
