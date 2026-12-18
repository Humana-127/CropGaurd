
import json
import logging
from pathlib import Path
from io import BytesIO

from PIL import Image, UnidentifiedImageError
from app.schemas.diagnosis import DiagnosisResult

logger = logging.getLogger(__name__)

# Optional ML imports
try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    from torchvision import models
except Exception as exc:
    torch = None
    nn = None
    transforms = None
    models = None
    logger.warning("PyTorch is unavailable: %s", exc)


class UnsupportedCropError(Exception):
    pass


class InvalidImageError(Exception):
    pass


class CalibrationUnavailableError(Exception):
    pass


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "cropguard_model.pth"
CLASSES_PATH = MODEL_DIR / "cropguard_classes.json"

SUPPORTED_CROPS = ["tomato", "potato", "pepper"]

MODEL = None
CLASSES = None
TRANSFORM = None
MODEL_ERROR = None

# Model scores are not calibrated probabilities.
# This threshold is a conservative rejection setting, not a guarantee.
CONFIDENCE_THRESHOLD = 0.70


def _normalise_label(label):
    """Convert the training dataset labels into CropGuard's label format."""
    crop_part, disease_part = label.split("___", 1)

    crop_map = {
        "Tomato": "tomato",
        "Potato": "potato",
        "Pepper,_bell": "pepper",
    }

    crop = crop_map.get(crop_part)

    if crop is None:
        raise ValueError(f"Unknown crop label: {crop_part}")

    disease = disease_part.lower().strip()

    if disease == "healthy":
        disease = "healthy"
    elif disease.startswith("spider_mites"):
        disease = "spider_mites"
    else:
        disease = (
            disease.replace(" ", "_")
            .replace("-", "_")
        )

    return f"{crop}__{disease}"


def _load_model():
    global MODEL, CLASSES, TRANSFORM, MODEL_ERROR

    if MODEL is not None:
        return

    if torch is None:
        MODEL_ERROR = "PyTorch or torchvision is unavailable."
        raise CalibrationUnavailableError(MODEL_ERROR)

    if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
        MODEL_ERROR = "Trained model files were not found."
        raise CalibrationUnavailableError(MODEL_ERROR)

    try:
        with open(CLASSES_PATH, "r", encoding="utf-8") as file:
            original_classes = json.load(file)

        if len(original_classes) != 15:
            raise ValueError(
                f"Expected 15 classes, found {len(original_classes)}."
            )

        CLASSES = [_normalise_label(label) for label in original_classes]

        model = models.mobilenet_v3_large(weights=None)
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features,
            len(CLASSES)
        )

        try:
            state_dict = torch.load(
                MODEL_PATH,
                map_location="cpu",
                weights_only=True
            )
        except TypeError:
            state_dict = torch.load(
                MODEL_PATH,
                map_location="cpu"
            )

        model.load_state_dict(state_dict)
        model.eval()

        TRANSFORM = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        MODEL = model
        MODEL_ERROR = None

        logger.info("CropGuard MobileNetV3 model loaded successfully.")

    except Exception as exc:
        MODEL_ERROR = str(exc)
        logger.exception("Could not load CropGuard model.")
        raise CalibrationUnavailableError(
            f"Could not load the trained model: {exc}"
        ) from exc


def supported_crops():
    return SUPPORTED_CROPS


def model_info():
    try:
        _load_model()
        loaded = True
        error = None
    except CalibrationUnavailableError as exc:
        loaded = False
        error = str(exc)

    return {
        "run": "mobilenet_v3_large",
        "mode": "real_inference" if loaded else "unavailable",
        "model_loaded": loaded,
        "demo_mode": False,
        "supported_crops": SUPPORTED_CROPS,
        "classes": len(CLASSES) if CLASSES else 15,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "calibration": "not_calibrated",
        "error": error,
    }



def predict_disease(image_bytes: bytes, crop: str = "tomato"):
    crop = crop.lower().strip()

    if crop not in SUPPORTED_CROPS:
        raise UnsupportedCropError(
            f"Unsupported crop: {crop}. Supported crops: {SUPPORTED_CROPS}"
        )

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "The uploaded file is not a valid image."
        ) from exc

    if image.width < 64 or image.height < 64:
        raise InvalidImageError(
            "Image is too small. Please upload a clearer leaf image."
        )

    _load_model()

    try:
        tensor = TRANSFORM(image).unsqueeze(0)

        with torch.inference_mode():
            logits = MODEL(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        # Select classes belonging to the chosen crop.
        crop_indices = [
            index for index, label in enumerate(CLASSES)
            if label.startswith(f"{crop}__")
        ]

        if not crop_indices:
            raise CalibrationUnavailableError(
                f"No trained classes found for {crop}."
            )

        # Normalize scores within the selected crop.
        crop_scores = probabilities[crop_indices]
        crop_scores = crop_scores / crop_scores.sum()

        sorted_positions = torch.argsort(
            crop_scores,
            descending=True
        )

        top_results = []

        for position in sorted_positions[:3]:
            class_index = crop_indices[int(position)]
            score = float(crop_scores[int(position)])
            label = CLASSES[class_index]

            top_results.append({
                "disease_name": label,
                "confidence": score,
            })

        best = top_results[0]
        disease_name = best["disease_name"]
        confidence = best["confidence"]

        is_healthy = disease_name.endswith("__healthy")
        is_uncertain = confidence < CONFIDENCE_THRESHOLD

        return DiagnosisResult(
            disease_name=disease_name,
            pest_name=None,
            confidence=confidence,
            is_healthy=is_healthy,
            is_uncertain=is_uncertain,
            top_3=top_results,
            demo_mode=False,
        )

    except CalibrationUnavailableError:
        raise
    except Exception as exc:
        logger.exception("Disease prediction failed.")
        raise CalibrationUnavailableError(
            f"Prediction failed: {exc}"
        ) from exc

