"""Chargement et gestion des modèles TensorFlow/Keras."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_tf = None
_keras = None


def _ensure_tensorflow():
    """Import paresseux de TensorFlow pour accélérer le démarrage Django."""
    global _tf, _keras
    if _tf is None:
        import tensorflow as tf

        tf.get_logger().setLevel("ERROR")
        _tf = tf
        _keras = tf.keras
    return _tf, _keras


def load_model(model_path: Path) -> Any | None:
    """
    Charge un modèle .h5, .keras ou SavedModel.
    Retourne None si le fichier est absent ou invalide.
    """
    if not model_path.exists():
        logger.warning("Modèle introuvable : %s", model_path)
        return None

    tf, keras = _ensure_tensorflow()
    try:
        if model_path.is_dir():
            return keras.models.load_model(str(model_path))
        suffix = model_path.suffix.lower()
        if suffix in (".h5", ".keras"):
            return keras.models.load_model(str(model_path))
        logger.error("Format de modèle non supporté : %s", model_path)
        return None
    except Exception as exc:
        logger.error("Erreur lors du chargement du modèle %s : %s", model_path, exc)
        return None


def is_demo_mode(config: dict, model_path: Path) -> bool:
    """Détermine si le mode démo doit être utilisé."""
    if config.get("demo_mode", True) and not model_path.exists():
        return True
    return False
