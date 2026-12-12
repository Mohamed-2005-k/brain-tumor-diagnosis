"""
Prétraitement des IRM 2D pour les trois modèles du pipeline.
Chaque fonction applique une chaîne de traitement distincte.
"""
from __future__ import annotations

from typing import TypedDict

import cv2
import numpy as np
import torch
from keras.applications.resnet50 import preprocess_input

# Normalisation ImageNet — identique à train_swin.py (Swin Small).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASSIFICATION_SIZE = (256, 256)


class ClassificationPreprocessResult(TypedDict):
    """Résultat du prétraitement classification : tenseur PyTorch + image affichable."""

    tensor: torch.Tensor
    display: np.ndarray


def crop_black_border(image: np.ndarray) -> np.ndarray:
    """Recadre les bordures noires autour de l'IRM."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    thresh = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)[1]
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return image

    x, y, w, h = cv2.boundingRect(coords)
    if len(image.shape) == 3:
        return image[y : y + h, x : x + w]
    return image[y : y + h, x : x + w]


def preprocess_for_detection(image: np.ndarray) -> np.ndarray:
    """
    Prétraitement Calqué sur dataset.py pour ResNet50.
    Niveaux de gris → 256x256 → Conversion RGB → preprocess_input Keras.
    """
    # 1. Grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 2. Resize strict à 256x256 (Bilinéaire comme dans test.py)
    resized = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_LINEAR)

    # 3. Conversion RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)

    # 4. Conversion float32 et prétraitement officiel ResNet50
    rgb_float = rgb.astype(np.float32)
    preprocessed = preprocess_input(rgb_float)

    return preprocessed


def preprocess_for_classification(image: np.ndarray) -> ClassificationPreprocessResult:
    """
    Prétraitement Swin Small : niveaux de gris → 256×256 → RGB → normalisation ImageNet.
    Retourne un tenseur PyTorch (C, H, W) prêt pour l'inférence et une image d'affichage.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    resized = cv2.resize(
        gray, CLASSIFICATION_SIZE, interpolation=cv2.INTER_LINEAR
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)

    # ToTensor + Normalize (équivalent torchvision, sans copie intermédiaire inutile).
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    normalized = (chw - mean) / std

    return {
        "tensor": torch.from_numpy(normalized),
        "display": rgb,
    }


def preprocess_for_segmentation(image: np.ndarray) -> np.ndarray:
    """
    Prétraitement U-Net 2D PyTorch (256x256).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    cropped = crop_black_border(gray)
    resized = cv2.resize(cropped, (256, 256), interpolation=cv2.INTER_LINEAR)

    normalized = resized.astype(np.float32) / 255.0

    rgb = np.stack([normalized, normalized, normalized], axis=-1)

    chw = np.transpose(rgb, (2, 0, 1))
    batch = np.expand_dims(chw, axis=0)
    return batch


def to_display_image(preprocessed: np.ndarray) -> np.ndarray:
    """Convertit une image prétraitée en image affichable (uint8 BGR)."""
    img = preprocessed.copy()

    if img.ndim == 4:
        img = img[0]
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = np.transpose(img, (1, 2, 0))

    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    elif img.min() < 0:
        img = img - img.min()
        if img.max() > 0:
            img = (img / img.max() * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    else:
        img = img.astype(np.uint8)

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 3 and img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)

    return img