from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODEL_REGISTRY = {
    "yolo26s_v5": {
        "name": "YOLO26s V5",
        "filename": "best-yolo26s-v5.pt",
        "thresholds": {
            0: 0.15,  # scratch
            1: 0.17,  # dent
        },
        "description": "Final YOLO26s model with optimized training and hard negatives.",
    },
    "yolo26s_v4": {
        "name": "YOLO26s V4",
        "filename": "best-yolo26s.pt",
        "thresholds": {
            0: 0.25,
            1: 0.25,
        },
        "description": "Earlier YOLO26s hard-negative experiment.",
    },
    "yolov8n_finetuned": {
        "name": "YOLOv8n Fine-tuned",
        "filename": "best-fine-tuned.pt",
        "thresholds": {
            0: 0.25,
            1: 0.25,
        },
        "description": "Fine-tuned YOLOv8n checkpoint.",
    },
    "yolov8n_pre_hardneg": {
        "name": "YOLOv8n Pre-Hard-Negative",
        "filename": "best.pt",
        "thresholds": {
            0: 0.25,
            1: 0.25,
        },
        "description": "YOLOv8n checkpoint used before hard-negative fine-tuning.",
    },
}

CLASS_NAMES = {
    0: "scratch",
    1: "dent",
}

DEFAULT_IMAGE_SIZE = 640
DEFAULT_NMS_IOU = 0.45
DEFAULT_DEVICE = "cpu"

_loaded_models = {}


def get_model_config(model_id: str) -> dict:
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model ID: {model_id}")

    return MODEL_REGISTRY[model_id]


def get_model_path(model_id: str) -> Path:
    config = get_model_config(model_id)
    model_path = ROOT / "models" / config["filename"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}"
        )

    return model_path


def get_available_models() -> dict:
    available = {}

    for model_id, config in MODEL_REGISTRY.items():
        path = ROOT / "models" / config["filename"]

        if path.exists():
            available[model_id] = config

    return available


def load_model(model_id: str):
    """
    Loads each model only once per Python process.
    """

    if model_id not in _loaded_models:
        from ultralytics import YOLO

        model_path = get_model_path(model_id)

        print(f"Loading model: {model_path.name}")

        _loaded_models[model_id] = YOLO(str(model_path))

    return _loaded_models[model_id]
