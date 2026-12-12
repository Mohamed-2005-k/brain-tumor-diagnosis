"""Segmentation U-Net 2D des tumeurs cérébrales (PyTorch)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp  # Ajout de ta librairie d'architecture

from core.services.model_loader import is_demo_mode
from core.services.preprocessing import preprocess_for_segmentation, to_display_image
from core.utils.config import load_config, resolve_model_path

logger = logging.getLogger(__name__)

_PYTORCH_EXTENSIONS = {".pt", ".pth", ".ckpt"}


class TumorSegmenter:
    """Produit un masque de segmentation 2D et une superposition colorée."""

    OVERLAY_COLOR = (0, 0, 255)  # Rouge BGR pour la tumeur

    def __init__(self, model_path: Path | None = None):
        config = load_config()
        path = model_path or resolve_model_path(
            config.get("models", {}).get("segmentation", "")
        )
        self.model_path = path
        self.demo_mode = is_demo_mode(config, path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None

        if not self.demo_mode:
            self.model = self._load_pytorch_model(path)
            # Si le modèle ne charge pas, on force le mode démo
            if self.model is None:
                logger.warning("Passage en mode démo pour la segmentation.")
                self.demo_mode = True

    def _load_pytorch_model(self, path: Path) -> torch.nn.Module | None:
        """Charge un modèle PyTorch (.pt, .pth, .ckpt)."""
        if not path.exists():
            logger.warning("Modèle introuvable : %s", path)
            return None

        suffix = path.suffix.lower()
        if suffix not in _PYTORCH_EXTENSIONS:
            logger.error(
                "Format de modèle non supporté pour PyTorch : %s (attendu : %s)",
                path,
                ", ".join(sorted(_PYTORCH_EXTENSIONS)),
            )
            return None

        try:
            # 1. Instanciation de l'architecture U-Net (comme dans ton script d'inférence)
            model = smp.Unet(
                encoder_name="resnet34",
                encoder_weights=None,
                in_channels=1,
                classes=1,
            )
            
            # 2. Chargement du state_dict depuis ton fichier .pth
            state_dict = torch.load(str(path), map_location=self.device, weights_only=False)
            
            # Gestion flexible selon la structure du fichier de sauvegarde
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                model.load_state_dict(state_dict["state_dict"])
            elif isinstance(state_dict, dict) and "model" in state_dict:
                model = state_dict["model"]
            else:
                model.load_state_dict(state_dict)

            model.to(self.device)
            model.eval()
            return model
            
        except Exception as exc:
            logger.error("Erreur lors du chargement du modèle %s : %s", path, exc)
            return None

    def predict(self, image: np.ndarray) -> dict[str, Any]:
        """Segmente la tumeur et génère masque + overlay."""
        preprocessed = preprocess_for_segmentation(image)
        display_preprocessed = self._batch_to_hwc(preprocessed)

        if self.demo_mode:
            mask = self._demo_mask(display_preprocessed)
        else:
            tensor = torch.from_numpy(preprocessed).float().to(self.device)
            
            # --- CORRECTION DES CANAUX ---
            # On force le tenseur à n'avoir qu'un seul canal (niveaux de gris)
            if tensor.ndim == 4 and tensor.shape[1] == 3:
                tensor = tensor[:, 0:1, :, :]
            elif tensor.ndim == 3 and tensor.shape[0] == 3:
                tensor = tensor[0:1, :, :]
            # -----------------------------

            with torch.no_grad():
                raw_pred = self.model(tensor)
                # Ajout de l'activation sigmoid comme dans ton script
                output = torch.sigmoid(raw_pred)

            mask = output.detach().cpu().numpy()
            mask = np.squeeze(mask, axis=0)
            if mask.ndim == 3:
                if mask.shape[0] == 1:
                    mask = mask[0]
                elif mask.shape[-1] == 1:
                    mask = mask[:, :, 0]
                else:
                    mask = mask.argmax(axis=0)
                    
            mask = (mask > 0.5).astype(np.uint8) * 255

        display_base = to_display_image(display_preprocessed)
        overlay = self._create_overlay(display_base, mask)

        return {
            "mask": mask,
            "overlay": overlay,
            "preprocessed": display_preprocessed,
            "demo_mode": self.demo_mode,
        }

    @staticmethod
    def _batch_to_hwc(batch: np.ndarray) -> np.ndarray:
        """Convertit (1, C, H, W) en (H, W, C) pour affichage et mode démo."""
        if batch.ndim == 4:
            return np.transpose(batch[0], (1, 2, 0))
        if batch.ndim == 3:
            return np.transpose(batch, (1, 2, 0))
        return batch

    def _demo_mask(self, preprocessed: np.ndarray) -> np.ndarray:
        """Masque circulaire simulé au centre de l'image."""
        h, w = preprocessed.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2 + np.random.randint(-10, 10), h // 2 + np.random.randint(-10, 10))
        radius = min(h, w) // 6
        cv2.circle(mask, center, radius, 255, -1)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.GaussianBlur(mask, (15, 15), 0)
        _, mask = cv2.threshold(mask, 50, 255, cv2.THRESH_BINARY)
        return mask

    def _create_overlay(
        self, base_image: np.ndarray, mask: np.ndarray, alpha: float = 0.45
    ) -> np.ndarray:
        """Superpose le masque coloré sur l'IRM prétraitée."""
        if len(base_image.shape) == 2:
            base = cv2.cvtColor(base_image, cv2.COLOR_GRAY2BGR)
        else:
            base = base_image.copy()

        if mask.shape[:2] != base.shape[:2]:
            mask = cv2.resize(mask, (base.shape[1], base.shape[0]))

        colored = np.zeros_like(base)
        colored[:, :] = self.OVERLAY_COLOR

        mask_bool = mask > 127
        overlay = base.copy()
        overlay[mask_bool] = cv2.addWeighted(
            base, 1 - alpha, colored, alpha, 0
        )[mask_bool]
        return overlay