# Brain Tumor Diagnosis System

Stage au Centre Hospitalier Universitaire Hassan II (Fès), juillet 2026.

Pipeline de deep learning pour l'aide au diagnostic des tumeurs cérébrales sur images IRM 2D : détection, classification multi-classe et segmentation.

## Fonctionnalités

- **Détection binaire** (ResNet50) : tumeur ou patient sain
- **Classification multi-classe** (Swin Transformer Small) : gliome, méningiome, adénome hypophysaire
- **Segmentation** (U-Net 2D, encodeur ResNet34) : masque et superposition
- **Rapport PDF** automatique téléchargeable
- **Mode démo** intégré (sans modèles réels)
- **Configuration** des chemins de modèles via interface web ou `config.yaml`

## Modèles entraînés (implémentés)

Trois poids sont fournis dans `models_weights/` (via Git LFS). Le fichier `model.pth` présent localement n'est **pas** utilisé par le code et n'est pas publié.

| Étape | Architecture | Fichier | Framework | Entrée | Rôle |
|-------|--------------|---------|-----------|--------|------|
| Détection | **ResNet50** | `final_model2.keras` | TensorFlow / Keras | 224×224×3 | Présence ou absence de tumeur |
| Classification | **Swin Transformer Small** (`swin_small_patch4_window7_224`) | `swin_small_best_weights.pth` | PyTorch (timm) | 256×256×3 | Glioma / Meningioma / Pituitary |
| Segmentation | **U-Net 2D** (encodeur **ResNet34**) | `best_unet_model.pth` | PyTorch (`segmentation_models_pytorch`) | 256×256×1 | Masque de la région tumorale |

### 1. Détection — ResNet50

- **Fichier :** `models_weights/final_model2.keras`
- **Architecture :** ResNet50 (Keras)
- **Tâche :** classification binaire (tumeur vs sain)
- **Chargement :** `core/services/detection.py` via `keras.models.load_model`
- **Prétraitement :** niveaux de gris, CLAHE, redimensionnement 224×224, prétraitement ImageNet ResNet50 (`keras.applications.resnet50.preprocess_input`)

### 2. Classification — Swin Transformer Small

- **Fichier :** `models_weights/swin_small_best_weights.pth`
- **Architecture :** Swin-S (`swin_small_patch4_window7_224`) + tête personnalisée à 3 classes
- **Tâche :** classification multi-classe (Glioma, Meningioma, Pituitary)
- **Chargement :** `core/services/classifier.py` et `core/services/swin_model.py`
- **Prétraitement :** niveaux de gris → 256×256 → RGB → normalisation ImageNet

### 3. Segmentation — U-Net 2D

- **Fichier :** `models_weights/best_unet_model.pth`
- **Architecture :** U-Net avec encodeur ResNet34 (`smp.Unet`, 1 canal d'entrée, 1 classe)
- **Tâche :** segmentation sémantique de la région tumorale
- **Chargement :** `core/services/segmenter.py`
- **Prétraitement :** redimensionnement 256×256, normalisation min-max

Configuration actuelle (`config.yaml`) :

```yaml
demo_mode: false
models:
  detection: models_weights/final_model2.keras
  classification: models_weights/swin_small_best_weights.pth
  segmentation: models_weights/best_unet_model.pth
```

Les poids volumineux sont versionnés avec **Git LFS**. Après le clone :

```bash
git lfs install
git lfs pull
```

## Prérequis

- Python 3.10 ou supérieur
- pip
- Git LFS (pour télécharger les modèles)

## Installation

```bash
git clone https://github.com/Mohamed-2005-k/brain-tumor-diagnosis.git
cd brain-tumor-diagnosis
git lfs pull

python -m venv venv
# Windows :
venv\Scripts\activate
# Linux/macOS :
source venv/bin/activate

pip install -r requirements.txt
```

## Lancement

```bash
python manage.py check
python manage.py runserver
```

Ouvrez **http://127.0.0.1:8000/**

## Structure du projet

```
brain_tumor_diagnosis/
├── manage.py
├── config.yaml
├── requirements.txt
├── brain_tumor_project/     # Configuration Django
├── core/
│   ├── services/
│   │   ├── preprocessing.py
│   │   ├── detection.py      # ResNet50
│   │   ├── classifier.py     # Swin Small
│   │   ├── swin_model.py
│   │   ├── segmenter.py      # U-Net + ResNet34
│   │   └── report.py
│   ├── templates/
│   └── static/
├── temp/
└── models_weights/
    ├── final_model2.keras              # ResNet50 — détection
    ├── swin_small_best_weights.pth     # Swin Small — classification
    └── best_unet_model.pth             # U-Net — segmentation
```

## Utilisation

1. Ouvrez le tableau de bord
2. Sélectionnez une image IRM (PNG, JPG, TIF)
3. Cliquez sur **Démarrer l'analyse**
4. Consultez les résultats et téléchargez le rapport PDF

Le pipeline enchaîne détection → classification → segmentation. Si aucune tumeur n'est détectée, la classification et la segmentation ne sont pas exécutées.

## Mode démo

Sans les fichiers de poids, le système peut fonctionner en mode démo (`demo_mode: true`) avec des prédictions simulées.

## Notes

- Usage recherche et éducatif uniquement : ne remplace pas un diagnostic médical.
- Les analyses sont éphémères (`temp/`).
- Ne publiez pas d'images patients.

## Licence

Projet à usage éducatif et de recherche.
