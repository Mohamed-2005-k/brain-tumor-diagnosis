"""Orchestration du pipeline d'analyse IRM."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.services.classifier import TumorClassifier
from core.services.detection import TumorDetector
from core.services.preprocessing import to_display_image
from core.services.report import generate_pdf_report
from core.services.segmenter import TumorSegmenter
from core.utils.config import save_results, write_progress

logger = logging.getLogger(__name__)

STEPS = [
    "Téléversement",
    "Prétraitement & inférence — Détection",
    "Prétraitement & inférence — Classification",
    "Prétraitement & inférence — Segmentation",
    "Terminé",
]


def _save_image(image: np.ndarray, path: Path) -> str:
    """Sauvegarde une image et retourne le chemin relatif pour l'URL."""
    cv2.imwrite(str(path), image)
    return str(path)


def run_pipeline(image_path: Path, job_dir: Path, patient_id: str, filename: str) -> dict[str, Any]:
    """
    Exécute le pipeline complet : détection → classification → segmentation.
    Met à jour la progression à chaque étape.
    """
    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError("Impossible de lire l'image. Formats supportés : PNG, JPG, TIF.")

    results: dict[str, Any] = {
        "patient_id": patient_id,
        "filename": filename,
        "datetime": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "images": {},
        "steps_completed": [],
    }

    # Étape 0 — Upload terminé
    write_progress(job_dir, 0, STEPS[0], 10)
    original_saved = job_dir / "original.png"
    _save_image(original, original_saved)
    results["images"]["original"] = f"/media/{patient_id}/original.png"

    # Étape 1 — Détection
    write_progress(job_dir, 1, STEPS[1], 25)
    detector = TumorDetector()
    detection_result = detector.predict(original)

    det_preprocessed = to_display_image(detection_result["preprocessed"])
    det_path = job_dir / "preprocessed_detection.png"
    _save_image(det_preprocessed, det_path)
    results["images"]["detection_preprocessed"] = f"/media/{patient_id}/preprocessed_detection.png"

    results["detection"] = {
        "label": detection_result["label"],
        "is_tumor": detection_result["is_tumor"],
        "confidence": detection_result["confidence"],
        "probability_tumor": detection_result["probability_tumor"],
        "demo_mode": detection_result["demo_mode"],
    }
    results["steps_completed"].append("detection")

    # Patient sain — arrêt du pipeline
    if not detection_result["is_tumor"]:
        write_progress(job_dir, 4, "Patient sain — analyse terminée", 100)
        results["final_diagnosis"] = "Patient Sain"
        results["classification"] = None
        results["segmentation"] = None

        pdf_path = job_dir / "rapport.pdf"
        pdf_data = {**results, "images": {
            "original_image": str(original_saved),
        }}
        generate_pdf_report(pdf_data, pdf_path)
        results["pdf_url"] = f"/media/{patient_id}/rapport.pdf"
        save_results(job_dir, results)
        return results

    # Étape 2 — Classification
    write_progress(job_dir, 2, STEPS[2], 55)
    classifier = TumorClassifier()
    classification_result = classifier.predict(original)

    clf_preprocessed = to_display_image(classification_result["preprocessed"])
    clf_path = job_dir / "preprocessed_classification.png"
    _save_image(clf_preprocessed, clf_path)
    results["images"]["classification_preprocessed"] = (
        f"/media/{patient_id}/preprocessed_classification.png"
    )

    results["classification"] = {
        "predicted_class": classification_result["predicted_class"],
        "predicted_class_fr": classification_result["predicted_class_fr"],
        "confidence": classification_result["confidence"],
        "probabilities": classification_result["probabilities"],
        "demo_mode": classification_result["demo_mode"],
    }
    results["steps_completed"].append("classification")

    # Étape 3 — Segmentation
    write_progress(job_dir, 3, STEPS[3], 80)
    segmenter = TumorSegmenter()
    segmentation_result = segmenter.predict(original)

    seg_preprocessed = to_display_image(segmentation_result["preprocessed"])
    seg_prep_path = job_dir / "preprocessed_segmentation.png"
    _save_image(seg_preprocessed, seg_prep_path)

    mask_path = job_dir / "mask.png"
    _save_image(segmentation_result["mask"], mask_path)

    overlay_path = job_dir / "overlay.png"
    _save_image(segmentation_result["overlay"], overlay_path)

    results["images"]["segmentation_preprocessed"] = (
        f"/media/{patient_id}/preprocessed_segmentation.png"
    )
    results["images"]["mask"] = f"/media/{patient_id}/mask.png"
    results["images"]["overlay"] = f"/media/{patient_id}/overlay.png"

    results["segmentation"] = {
        "demo_mode": segmentation_result["demo_mode"],
    }
    results["steps_completed"].append("segmentation")
    results["final_diagnosis"] = (
        f"Tumeur — {classification_result['predicted_class_fr']}"
    )

    # Étape 4 — Terminé + PDF
    write_progress(job_dir, 4, STEPS[4], 100)

    pdf_path = job_dir / "rapport.pdf"
    pdf_data = {
        **results,
        "images": {
            "original_image": str(original_saved),
            "mask_image": str(mask_path),
            "overlay_image": str(overlay_path),
        },
    }
    generate_pdf_report(pdf_data, pdf_path)
    results["pdf_url"] = f"/media/{patient_id}/rapport.pdf"

    save_results(job_dir, results)
    return results
