"""Utilitaires de configuration et gestion des fichiers temporaires."""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from django.conf import settings


def load_config() -> dict[str, Any]:
    """Charge config.yaml ou retourne une configuration par défaut."""
    config_path = Path(settings.CONFIG_PATH)
    if not config_path.exists():
        return {
            "models": {
                "detection": "models_weights/detection_model.h5",
                "classification": "models_weights/swin_small_best_weights.pth",
                "segmentation": "models_weights/segmentation_model.pt",
            },
            "demo_mode": True,
        }
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_config(config: dict[str, Any]) -> None:
    """Sauvegarde la configuration dans config.yaml."""
    config_path = Path(settings.CONFIG_PATH)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


def resolve_model_path(relative_or_absolute: str) -> Path:
    """Résout un chemin de modèle (relatif au projet ou absolu)."""
    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path
    return Path(settings.BASE_DIR) / path


def generate_patient_id() -> str:
    """Génère un identifiant patient unique pour l'analyse éphémère."""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    short_uuid = uuid.uuid4().hex[:6].upper()
    return f"PAT-{timestamp}-{short_uuid}"


def create_job_directory(patient_id: str) -> Path:
    """Crée un dossier temporaire pour une analyse."""
    job_dir = Path(settings.TEMP_DIR) / patient_id
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def write_progress(job_dir: Path, step: int, message: str, percent: int) -> None:
    """Écrit la progression de l'analyse dans un fichier JSON."""
    progress = {
        "step": step,
        "message": message,
        "percent": percent,
        "timestamp": datetime.now().isoformat(),
    }
    progress_file = job_dir / "progress.json"
    with open(progress_file, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False)


def read_progress(job_dir: Path) -> dict[str, Any]:
    """Lit la progression actuelle."""
    progress_file = job_dir / "progress.json"
    if not progress_file.exists():
        return {"step": 0, "message": "En attente...", "percent": 0}
    with open(progress_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _to_json_serializable(obj: Any) -> Any:
    """Convertit les types NumPy en types Python natifs pour JSON."""
    if isinstance(obj, dict):
        return {k: _to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_results(job_dir: Path, results: dict[str, Any]) -> None:
    """Sauvegarde les résultats finaux de l'analyse."""
    results_file = job_dir / "results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(_to_json_serializable(results), f, ensure_ascii=False, indent=2)


def load_results(job_dir: Path) -> dict[str, Any] | None:
    """Charge les résultats d'une analyse."""
    results_file = job_dir / "results.json"
    if not results_file.exists():
        return None
    with open(results_file, "r", encoding="utf-8") as f:
        return json.load(f)


def cleanup_old_jobs(max_age_hours: int = 24) -> None:
    """Supprime les dossiers temporaires trop anciens."""
    temp_dir = Path(settings.TEMP_DIR)
    if not temp_dir.exists():
        return

    cutoff = datetime.now().timestamp() - (max_age_hours * 3600)
    for job_dir in temp_dir.iterdir():
        if not job_dir.is_dir():
            continue
        if job_dir.stat().st_mtime < cutoff:
            shutil.rmtree(job_dir, ignore_errors=True)
