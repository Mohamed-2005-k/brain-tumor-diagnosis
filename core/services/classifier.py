"""Classification multi-classe de tumeurs — Swin Transformer Small (PyTorch)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.services.classification_cache import get_classification_model
from core.services.model_loader import is_demo_mode
from core.services.preprocessing import preprocess_for_classification
from core.utils.config import load_config, resolve_model_path

logger = logging.getLogger(__name__)


class TumorClassifier:
    """Classifie le type de tumeur : Glioma, Meningioma, Pituitary."""

    CLASSES = ["Glioma", "Meningioma", "Pituitary"]
    CLASSES_FR = {
        "Glioma": "Gliome",
        "Meningioma": "Méningiome",
        "Pituitary": "Pituitary",
    }

    def __init__(self, model_path: Path | None = None):
        config = load_config()
        path = model_path or resolve_model_path(
            config.get("models", {}).get("classification", "")
        )
        self.model_path = path
        self.demo_mode = is_demo_mode(config, path)
        self.model = None
        self.device = torch.device("cpu")

        if not self.demo_mode:
            self.model, self.device = get_classification_model(path)
            if self.model is None:
                logger.warning("Passage en mode démo pour la classification.")
                self.demo_mode = True

    def predict(self, image: np.ndarray) -> dict[str, Any]:
        """Classifie le type tumoral à partir de l'image originale."""
        preprocessed = preprocess_for_classification(image)
        display_image = preprocessed["display"]

        if self.demo_mode:
            return self._demo_predict(display_image)

        batch = preprocessed["tensor"].unsqueeze(0).to(self.device, non_blocking=True)

        with torch.inference_mode():
            logits = self.model(batch)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

        probabilities = probabilities / probabilities.sum()
        class_idx = int(np.argmax(probabilities))
        predicted_class = self.CLASSES[class_idx]

        class_probs = {
            cls: round(float(probabilities[i]) * 100, 2)
            for i, cls in enumerate(self.CLASSES)
        }

        return {
            "predicted_class": predicted_class,
            "predicted_class_fr": self.CLASSES_FR[predicted_class],
            "confidence": round(float(probabilities[class_idx]) * 100, 2),
            "probabilities": class_probs,
            "preprocessed": display_image,
            "demo_mode": False,
        }

    def _demo_predict(self, display_image: np.ndarray) -> dict[str, Any]:
        """Prédiction simulée avec distribution réaliste."""
        center = display_image[display_image.shape[0] // 2, display_image.shape[1] // 2]
        idx = int(center.mean() * 10) % 3
        base_probs = [0.15, 0.15, 0.15]
        base_probs[idx] = 0.55
        remaining = 0.30
        for i in range(3):
            if i != idx:
                base_probs[i] = remaining / 2

        class_probs = {
            cls: round(base_probs[i] * 100, 2) for i, cls in enumerate(self.CLASSES)
        }
        predicted_class = self.CLASSES[idx]

        return {
            "predicted_class": predicted_class,
            "predicted_class_fr": self.CLASSES_FR[predicted_class],
            "confidence": class_probs[predicted_class],
            "probabilities": class_probs,
            "preprocessed": display_image,
            "demo_mode": True,
        }
