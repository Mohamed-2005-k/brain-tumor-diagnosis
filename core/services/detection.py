"""Détection binaire de tumeur — ResNet50."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from core.services.model_loader import is_demo_mode
from keras.models import load_model
from core.services.preprocessing import preprocess_for_detection
from core.utils.config import load_config, resolve_model_path

logger = logging.getLogger(__name__)


class TumorDetector:
    """Détecte la présence ou l'absence de tumeur sur une IRM 2D."""

    # CORRECTION ICI : L'index 0 est la Tumeur, l'index 1 est Sain (selon config.py)
    LABELS = {0: "Tumeur", 1: "Sain"}

    def __init__(self, model_path: Path | None = None):
        config = load_config()
        path = model_path or resolve_model_path(
            config.get("models", {}).get("detection", "")
        )
        self.model_path = path
        self.demo_mode = is_demo_mode(config, path)
        self.model = None if self.demo_mode else load_model(path, compile=False)

        if not self.demo_mode and self.model is None:
            logger.warning("Passage en mode démo pour la détection.")
            self.demo_mode = True

    def predict(self, image: np.ndarray) -> dict[str, Any]:
        preprocessed = preprocess_for_detection(image)

        if self.demo_mode:
            return self._demo_predict(preprocessed)

        batch = np.expand_dims(preprocessed, axis=0)
        prediction = self.model.predict(batch, verbose=0)
        
        # CORRECTION ICI : On lit l'index 0 qui correspond à "Tumor"
        prob_tumor = float(prediction[0][0])
        prob_tumor = max(0.0, min(1.0, prob_tumor))
        
        is_tumor = prob_tumor >= 0.5
        confidence = prob_tumor if is_tumor else (1.0 - prob_tumor)

        return {
            "label": self.LABELS[0 if is_tumor else 1],
            "is_tumor": is_tumor,
            "confidence": round(confidence * 100, 2),
            "probability_tumor": round(prob_tumor * 100, 2),
            "preprocessed": preprocessed,
            "demo_mode": False,
        }

    def _demo_predict(self, preprocessed: np.ndarray) -> dict[str, Any]:
        intensity = preprocessed.mean()
        variance = preprocessed.var()
        prob_tumor = min(0.95, max(0.05, 0.3 + variance * 2 + (0.5 - abs(intensity - 0.5))))
        is_tumor = prob_tumor >= 0.5
        confidence = prob_tumor if is_tumor else (1.0 - prob_tumor)

        return {
            "label": self.LABELS[0 if is_tumor else 1],
            "is_tumor": is_tumor,
            "confidence": round(confidence * 100, 2),
            "probability_tumor": round(prob_tumor * 100, 2),
            "preprocessed": preprocessed,
            "demo_mode": True,
        }