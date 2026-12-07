"""Pure utilities shared by the TobGrade website (no Streamlit dependency)."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

CLASS_NAMES = ("L1L", "L2L", "L3L")
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000

GRADE_INFO = {
    "L1L": {
        "name": "Choice Quality · Lemon",
        "description": "The model predicts a choice-quality, lemon-colored cured tobacco leaf (dataset grading scheme).",
        "recall": 0.635,
    },
    "L2L": {
        "name": "Fine Quality · Lemon",
        "description": "The model predicts a fine-quality, lemon-colored cured tobacco leaf (dataset grading scheme).",
        "recall": 0.425,
    },
    "L3L": {
        "name": "Good Quality · Lemon",
        "description": "The model predicts a good-quality, lemon-colored cured tobacco leaf (dataset grading scheme).",
        "recall": 0.579,
    },
}


def read_classes(path: Path) -> list[str]:
    """Read Colab's `classes.json` (JSON array) in its original training order."""
    content: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, list) or len(content) != 3 or any(not isinstance(x, str) for x in content):
        raise ValueError("classes.json must be a JSON list with three grade names.")
    if set(content) != set(CLASS_NAMES):
        raise ValueError("classes.json must contain L1L, L2L, and L3L exactly once.")
    return content


def open_leaf_photo(data: bytes) -> Image.Image:
    """Open uploaded JPG/PNG safely, adjusting the phone's EXIF orientation."""
    if not data:
        raise ValueError("Please choose a nonempty image file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("This photo exceeds the 12 MB upload limit. Please reduce its size.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("JPEG", "PNG"):
                raise ValueError("Only JPG and PNG images are supported.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("This photo has too many pixels. Try a smaller image.")
            result = ImageOps.exif_transpose(image).convert("RGB")
            result.load()
            return result
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The image could not be read. Please upload a valid JPG or PNG.") from exc


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_predictions(raw_probabilities: Any, classes: list[str]) -> dict[str, Any]:
    """Turn a softmax output into a genuine predicted grade, with integrity checks."""
    probabilities = np.asarray(raw_probabilities, dtype=np.float32)
    if probabilities.shape == (1, len(classes)):
        probabilities = probabilities[0]
    if probabilities.shape != (len(classes),):
        raise ValueError(f"Expected {len(classes)} output probabilities; got {probabilities.shape}.")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < -1e-5):
        raise ValueError("The model returned invalid probability values.")
    if not np.isclose(float(probabilities.sum()), 1.0, atol=0.025):
        raise ValueError("Model outputs do not look like softmax probabilities.")
    best_index = int(np.argmax(probabilities))
    return {
        "grade": classes[best_index],
        "confidence": float(probabilities[best_index]),
        "scores": {name: float(probabilities[idx]) for idx, name in enumerate(classes)},
    }


def read_gate_settings(path: Path) -> dict[str, float]:
    """Load calibrated decision threshold for an independently trained binary verifier."""
    config = json.loads(path.read_text(encoding="utf-8"))
    threshold = config.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)):
        raise ValueError("gate_config.json must include numeric 'threshold'.")
    threshold = float(threshold)
    if not 0.0 < threshold < 1.0:
        raise ValueError("Gate threshold must be greater than 0 and less than 1.")
    if config.get("positive_class") != "tobacco":
        raise ValueError("Gate positive_class must be 'tobacco' (sigmoid score 1 = tobacco).")
    return {"threshold": threshold}


def gate_decision(raw_score: Any, threshold: float) -> dict[str, Any]:
    """Make a fail-closed decision on a binary model's sigmoid output."""
    array = np.asarray(raw_score, dtype=np.float32)
    if array.shape not in {(1,), (1, 1), ()}:
        raise ValueError(f"Expected one tobacco-verifier score, got {array.shape}.")
    score = float(array.reshape(-1)[0])
    if not np.isfinite(score) or not (0.0 <= score <= 1.0):
        raise ValueError("Invalid tobacco verification score.")
    if not 0.0 < threshold < 1.0:
        raise ValueError("Invalid tobacco acceptance threshold.")
    return {"accepted": score >= threshold, "tobacco_score": score}
