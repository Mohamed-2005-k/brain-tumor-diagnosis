"""Génération de rapports PDF pour les analyses IRM."""
from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _build_conclusion(results: dict[str, Any]) -> str:
    """Génère une conclusion automatique en français."""
    detection = results.get("detection", {})
    if not detection.get("is_tumor"):
        return (
            "L'analyse automatique n'a détecté aucune lésion suspecte sur l'IRM fournie. "
            "Le patient est classé comme sain selon le modèle de détection. "
            "Une validation clinique reste indispensable."
        )

    classification = results.get("classification", {})
    predicted = classification.get("predicted_class_fr", "Non déterminé")
    confidence = classification.get("confidence", 0)

    return (
        f"Une tumeur cérébrale a été détectée avec une confiance de "
        f"{detection.get('confidence', 0):.1f}%. "
        f"La classification suggère un {predicted} "
        f"(probabilité principale : {confidence:.1f}%). "
        f"La segmentation a permis de localiser la région affectée. "
        f"Ce rapport est généré automatiquement et doit être interprété "
        f"par un professionnel de santé qualifié."
    )


def generate_pdf_report(results: dict[str, Any], output_path: Path) -> Path:
    """
    Génère un rapport PDF téléchargeable.
    Inclut métadonnées, résultats et images clés.
    """
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#1a5276"),
        alignment=TA_CENTER,
        spaceAfter=12,
    )
    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#2874a6"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["Normal"],
        fontSize=10,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )

    story = []
    story.append(Paragraph("Rapport d'Analyse IRM — Tumeur Cérébrale", title_style))
    story.append(
        Paragraph(
            "Système de diagnostic par apprentissage profond",
            ParagraphStyle("Sub", parent=styles["Normal"], alignment=TA_CENTER, fontSize=9),
        )
    )
    story.append(Spacer(1, 0.5 * cm))

    # Métadonnées
    meta_data = [
        ["Identifiant patient", results.get("patient_id", "N/A")],
        ["Fichier source", results.get("filename", "N/A")],
        ["Date et heure", results.get("datetime", datetime.now().strftime("%d/%m/%Y %H:%M"))],
    ]
    meta_table = Table(meta_data, colWidths=[5 * cm, 11 * cm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#ebf5fb")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 0.5 * cm))

    # Détection
    story.append(Paragraph("1. Résultat de la détection", heading_style))
    detection = results.get("detection", {})
    det_text = (
        f"<b>Résultat :</b> {detection.get('label', 'N/A')}<br/>"
        f"<b>Confiance :</b> {detection.get('confidence', 0):.1f}%"
    )
    story.append(Paragraph(det_text, body_style))

    # Classification (si tumeur)
    if detection.get("is_tumor") and results.get("classification"):
        story.append(Paragraph("2. Classification tumorale", heading_style))
        clf = results["classification"]
        clf_text = (
            f"<b>Classe prédite :</b> {clf.get('predicted_class_fr', 'N/A')}<br/>"
            f"<b>Confiance principale :</b> {clf.get('confidence', 0):.1f}%"
        )
        story.append(Paragraph(clf_text, body_style))

        prob_rows = [["Classe", "Probabilité (%)"]]
        for cls, prob in clf.get("probabilities", {}).items():
            prob_rows.append([cls, f"{prob:.1f}"])
        prob_table = Table(prob_rows, colWidths=[8 * cm, 4 * cm])
        prob_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2874a6")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                    ("ALIGN", (1, 1), (1, -1), "CENTER"),
                ]
            )
        )
        story.append(prob_table)

    # Images
    story.append(Paragraph("Images d'analyse", heading_style))
    img_width = 14 * cm
    for label, key in [
        ("IRM originale", "original_image"),
        ("Masque de segmentation", "mask_image"),
        ("Superposition segmentation", "overlay_image"),
    ]:
        img_path = results.get("images", {}).get(key)
        if img_path and Path(img_path).exists():
            story.append(Paragraph(f"<i>{label}</i>", body_style))
            story.append(Image(str(img_path), width=img_width, height=img_width * 0.75))
            story.append(Spacer(1, 0.3 * cm))

    # Conclusion
    story.append(Paragraph("Conclusion", heading_style))
    conclusion = _build_conclusion(results)
    story.append(Paragraph(conclusion, body_style))
    story.append(Spacer(1, 0.5 * cm))
    story.append(
        Paragraph(
            "<i>Ce document est produit automatiquement à des fins de recherche. "
            "Il ne remplace pas un diagnostic médical professionnel.</i>",
            ParagraphStyle("Disclaimer", parent=body_style, fontSize=8, textColor=colors.grey),
        )
    )

    doc.build(story)
    return output_path


def generate_pdf_bytes(results: dict[str, Any]) -> bytes:
    """Génère le PDF en mémoire pour téléchargement HTTP."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    # Réutilise la logique via fichier temporaire
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    generate_pdf_report(results, tmp_path)
    pdf_bytes = tmp_path.read_bytes()
    tmp_path.unlink(missing_ok=True)
    return pdf_bytes
