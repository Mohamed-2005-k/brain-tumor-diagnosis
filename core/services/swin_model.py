"""
Architecture Swin Transformer Small pour la classification IRM (3 classes).
Alignée sur train_swin.py — timm + tête personnalisée.
"""
from __future__ import annotations

import logging
from pathlib import Path

import timm
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

SWIN_MODEL_NAME = "swin_small_patch4_window7_224"
NUM_CLASSES = 3
CLASSIFICATION_INPUT_SIZE = 256
PYTORCH_EXTENSIONS = {".pth", ".pt", ".ckpt"}


class SwinClassificationHead(nn.Module):
    """LayerNorm → Linear+GELU → Dropout → Linear (logits)."""

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.projection = nn.Linear(in_features, in_features)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.act(self.projection(x))
        x = self.dropout(x)
        return self.classifier(x)


def build_swin_model(num_classes: int = NUM_CLASSES, pretrained: bool = False) -> nn.Module:
    """Construit Swin-Small + tête de classification."""
    backbone = timm.create_model(
        SWIN_MODEL_NAME,
        pretrained=pretrained,
        num_classes=0,
        img_size=CLASSIFICATION_INPUT_SIZE,
    )

    class SwinClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = backbone
            self.head = SwinClassificationHead(backbone.num_features, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.backbone(x))

    return SwinClassifier()


def _extract_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    """Extrait le state_dict depuis un fichier .pth (poids seuls ou checkpoint complet)."""
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint
    raise ValueError("Format de checkpoint PyTorch non reconnu.")


def load_swin_weights(model: nn.Module, path: Path, device: torch.device) -> None:
    """Charge les poids Swin depuis un fichier .pth."""
    checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    state_dict = _extract_state_dict(checkpoint)
    model.load_state_dict(state_dict)


def validate_swin_checkpoint(path: Path, device: torch.device | None = None) -> None:
    """
    Vérifie qu'un fichier .pth est un modèle Swin valide (chargement + inférence test).
    Lève ValueError si le fichier est invalide.
    """
    if path.suffix.lower() not in PYTORCH_EXTENSIONS:
        raise ValueError(f"Extension non supportée : {path.suffix} (attendu : .pth)")

    if not path.exists():
        raise ValueError(f"Fichier introuvable : {path}")

    dev = device or torch.device("cpu")
    model = build_swin_model(num_classes=NUM_CLASSES, pretrained=False)
    load_swin_weights(model, path, dev)
    model.to(dev)
    model.eval()

    with torch.inference_mode():
        dummy = torch.zeros(1, 3, CLASSIFICATION_INPUT_SIZE, CLASSIFICATION_INPUT_SIZE, device=dev)
        output = model(dummy)
        if output.shape != (1, NUM_CLASSES):
            raise ValueError(
                f"Sortie inattendue : {tuple(output.shape)} (attendu : (1, {NUM_CLASSES}))"
            )

    logger.info("Checkpoint Swin validé : %s", path)
