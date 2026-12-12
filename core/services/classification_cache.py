"""
Cache singleton pour le modèle de classification Swin (PyTorch).
Le modèle n'est chargé qu'une seule fois ; rechargement si le chemin ou le fichier change.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import torch
import torch.nn as nn

from core.services.swin_model import build_swin_model, load_swin_weights

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_cache: dict = {
    "path": None,
    "mtime": None,
    "model": None,
    "device": None,
}


def _get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    return device


def get_classification_model(path: Path) -> tuple[nn.Module | None, torch.device]:
    """
    Retourne le modèle Swin mis en cache (ou le charge si nécessaire).
    Retourne (None, device) si le chargement échoue.
    """
    global _cache

    if not path.exists():
        logger.warning("Modèle de classification introuvable : %s", path)
        return None, _get_device()

    try:
        mtime = path.stat().st_mtime
    except OSError as exc:
        logger.error("Impossible de lire le modèle %s : %s", path, exc)
        return None, _get_device()

    with _lock:
        if (
            _cache["model"] is not None
            and _cache["path"] == path
            and _cache["mtime"] == mtime
        ):
            return _cache["model"], _cache["device"]

        device = _get_device()
        try:
            model = build_swin_model(pretrained=False)
            load_swin_weights(model, path, device)
            model.to(device)
            model.eval()
        except Exception as exc:
            logger.error("Erreur chargement modèle Swin %s : %s", path, exc)
            return None, device

        _cache.update({"path": path, "mtime": mtime, "model": model, "device": device})
        logger.info("Modèle Swin chargé et mis en cache : %s (%s)", path, device)
        return model, device


def invalidate_classification_cache() -> None:
    """Invalide le cache (après upload d'un nouveau .pth par l'administrateur)."""
    global _cache
    with _lock:
        _cache = {"path": None, "mtime": None, "model": None, "device": None}
    logger.info("Cache du modèle de classification invalidé.")
