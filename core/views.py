"""Vues Django — dashboard, paramètres et analyses (stockage disque uniquement)."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.http import FileResponse, Http404, JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_GET, require_POST

from core.services.classification_cache import invalidate_classification_cache
from core.services.pipeline import run_pipeline
from core.services.swin_model import PYTORCH_EXTENSIONS, validate_swin_checkpoint
from core.utils.config import (
    cleanup_old_jobs,
    create_job_directory,
    generate_patient_id,
    load_config,
    load_results,
    read_progress,
    resolve_model_path,
    save_config,
    write_progress,
)

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _job_dir(patient_id: str) -> Path:
    """Retourne le dossier d'une analyse ; lève 404 s'il n'existe pas."""
    job_dir = Path(settings.TEMP_DIR) / patient_id
    if not job_dir.is_dir():
        raise Http404("Analyse introuvable.")
    return job_dir


def _save_uploaded_model(uploaded, dest: Path) -> None:
    """Écrit un fichier modèle téléversé sur le disque."""
    with open(dest, "wb") as f:
        for chunk in uploaded.chunks():
            f.write(chunk)


def _remove_old_model(relative_path: str) -> None:
    """Supprime l'ancien fichier modèle s'il existe dans models_weights."""
    if not relative_path:
        return
    old_path = resolve_model_path(relative_path)
    if old_path.exists() and old_path.is_file():
        try:
            old_path.unlink()
        except OSError as exc:
            logger.warning("Impossible de supprimer l'ancien modèle %s : %s", old_path, exc)


def _handle_classification_upload(
    uploaded, config: dict
) -> tuple[bool, str]:
    """
    Valide, remplace et enregistre un modèle de classification Swin (.pth).
    Retourne (succès, message).
    """
    ext = Path(uploaded.name).suffix.lower()
    if ext not in PYTORCH_EXTENSIONS:
        return False, "Le modèle de classification doit être un fichier .pth (PyTorch)."

    dest = Path(settings.MODELS_DIR) / uploaded.name
    _save_uploaded_model(uploaded, dest)

    try:
        validate_swin_checkpoint(dest)
    except ValueError as exc:
        dest.unlink(missing_ok=True)
        return False, f"Fichier .pth invalide : {exc}"

    old_relative = config.get("models", {}).get("classification", "")
    if old_relative and f"models_weights/{uploaded.name}" != old_relative:
        _remove_old_model(old_relative)

    config.setdefault("models", {})["classification"] = f"models_weights/{uploaded.name}"
    invalidate_classification_cache()
    return True, f"Modèle de classification Swin enregistré : {uploaded.name}"


def dashboard(request):
    """Tableau de bord — lancement d'analyse IRM."""
    cleanup_old_jobs()
    return render(request, "dashboard.html")


def settings_page(request):
    """Paramètres d'apparence et configuration des modèles IA."""
    config = load_config()
    models = config.get("models", {})
    model_status = {}
    for key, path_str in models.items():
        path = resolve_model_path(path_str)
        model_status[key] = {
            "path": path_str,
            "exists": path.exists(),
            "absolute": str(path),
        }
    return render(
        request,
        "settings.html",
        {
            "models": model_status,
            "demo_mode": config.get("demo_mode", True),
        },
    )


@require_POST
def save_settings(request):
    """Sauvegarde les chemins de modèles depuis le formulaire."""
    config = load_config()
    old_classification_path = config.get("models", {}).get("classification", "")
    path_notices: list[tuple[bool, str]] = []

    for key in ("detection", "classification", "segmentation"):
        path_value = request.POST.get(f"model_{key}", "").strip()
        if path_value:
            config.setdefault("models", {})[key] = path_value

    new_classification_path = config.get("models", {}).get("classification", "")
    if new_classification_path != old_classification_path:
        invalidate_classification_cache()
        if new_classification_path:
            resolved = resolve_model_path(new_classification_path)
            if resolved.exists():
                try:
                    validate_swin_checkpoint(resolved)
                except ValueError as exc:
                    path_notices.append(
                        (False, f"Modèle de classification invalide : {exc}")
                    )

    config["demo_mode"] = request.POST.get("demo_mode") == "on"

    upload_notices: list[tuple[bool, str]] = []

    for key in ("detection", "classification", "segmentation"):
        uploaded = request.FILES.get(f"upload_{key}")
        if not uploaded:
            continue

        if key == "classification":
            ok, msg = _handle_classification_upload(uploaded, config)
            upload_notices.append((ok, msg))
            continue

        dest = Path(settings.MODELS_DIR) / uploaded.name
        _save_uploaded_model(uploaded, dest)
        config.setdefault("models", {})[key] = f"models_weights/{uploaded.name}"
        upload_notices.append((True, f"Modèle {key} enregistré : {uploaded.name}"))

    save_config(config)

    all_notices = path_notices + upload_notices
    if all_notices:
        for ok, msg in all_notices:
            if ok:
                messages.success(request, msg)
            else:
                messages.error(request, msg)
    else:
        messages.success(request, "Configuration enregistrée.")

    return redirect("settings")


@require_POST
def start_analysis(request):
    """Démarre l'analyse en arrière-plan (résultats sur disque uniquement)."""
    uploaded = request.FILES.get("mri_image")
    if not uploaded:
        return JsonResponse({"error": "Aucune image fournie."}, status=400)

    ext = Path(uploaded.name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return JsonResponse(
            {"error": "Format non supporté. Utilisez PNG, JPG ou TIF."},
            status=400,
        )

    patient_id = generate_patient_id()
    job_dir = create_job_directory(patient_id)

    image_path = job_dir / f"upload{ext}"
    with open(image_path, "wb") as f:
        for chunk in uploaded.chunks():
            f.write(chunk)

    write_progress(job_dir, 0, "Téléversement terminé", 5)

    def _run():
        try:
            run_pipeline(image_path, job_dir, patient_id, uploaded.name)
        except Exception as exc:
            logger.exception("Erreur pipeline : %s", exc)
            write_progress(job_dir, -1, f"Erreur : {exc}", 0)
            save_error = {"error": str(exc), "patient_id": patient_id}
            with open(job_dir / "results.json", "w", encoding="utf-8") as f:
                json.dump(save_error, f)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    return JsonResponse({"patient_id": patient_id, "status": "started"})


@require_GET
def get_progress(request, patient_id):
    """Retourne la progression de l'analyse via AJAX."""
    job_dir = _job_dir(patient_id)
    progress = read_progress(job_dir)
    results = load_results(job_dir)

    if results is not None and "error" in results:
        return JsonResponse(
            {
                "step": -1,
                "message": results["error"],
                "percent": 0,
                "done": True,
                "error": results["error"],
            }
        )

    done = results is not None and "error" not in results
    return JsonResponse(
        {
            "step": progress.get("step", 0),
            "message": progress.get("message", ""),
            "percent": progress.get("percent", 0),
            "done": done,
            "error": None,
        }
    )


def result_page(request, patient_id):
    """Affiche les résultats d'une analyse (fichiers dans temp/)."""
    job_dir = _job_dir(patient_id)
    results = load_results(job_dir)

    if results is None:
        return render(
            request,
            "result.html",
            {"patient_id": patient_id, "loading": True},
        )

    if "error" in results:
        return render(
            request,
            "result.html",
            {
                "patient_id": patient_id,
                "error": results["error"],
            },
        )

    return render(
        request,
        "result.html",
        {
            "patient_id": patient_id,
            "results": results,
            "loading": False,
            "images_json": json.dumps(results.get("images", {})),
        },
    )


@require_GET
def get_results_json(request, patient_id):
    """API JSON des résultats complets."""
    job_dir = _job_dir(patient_id)
    results = load_results(job_dir)
    if not results or "error" in results:
        return JsonResponse({"error": "Résultats non disponibles."}, status=404)
    return JsonResponse(results)


@require_GET
def download_pdf(request, patient_id):
    """Télécharge le rapport PDF généré."""
    job_dir = _job_dir(patient_id)
    pdf_path = job_dir / "rapport.pdf"
    if not pdf_path.exists():
        raise Http404("Rapport PDF introuvable.")

    return FileResponse(
        open(pdf_path, "rb"),
        as_attachment=True,
        filename=f"rapport_{patient_id}.pdf",
        content_type="application/pdf",
    )
