# Brain Tumor Diagnosis System

Stage au Centre Hospitalier Universitaire Hassan II (Fès), juillet 2026.

Les notebooks d'entraînement sont dans `training/resnet` (ResNet50, détection) et `training/swin` (Swin Transformer Small). La segmentation U-Net 2D est dans `core/services/segmenter.py`.

Système web Django de détection, classification et segmentation de tumeurs cérébrales à partir d'IRM 2D, basé sur l'apprentissage profond.

## Fonctionnalités

- **Détection binaire** (ResNet50) : tumeur ou patient sain
- **Classification multi-classe** (ResNet50) : Glioma, Méningiome, Adénome hypophysaire
- **Segmentation** (U-Net 2D) : masque et superposition
- **Rapport PDF** automatique téléchargeable
- **Mode démo** intégré (sans modèles réels)
- **Configuration** des chemins de modèles via interface web

## Prérequis

- Python 3.10 ou supérieur
- pip

## Installation

```bash
cd brain_tumor_project

# Créer un environnement virtuel (recommandé)
python -m venv venv

# Activer l'environnement
# Windows :
venv\Scripts\activate
# Linux/macOS :
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

## Lancement

```bash
python manage.py check
python manage.py runserver
```

Ouvrez votre navigateur à l'adresse : **http://127.0.0.1:8000/**

## Structure du projet

```
brain_tumor_project/
├── manage.py
├── config.yaml              # Configuration des chemins de modèles
├── requirements.txt
├── brain_tumor_project/     # Configuration Django
├── core/                    # Application principale
│   ├── views.py
│   ├── services/            # Pipeline IA
│   │   ├── preprocessing.py
│   │   ├── detection.py
│   │   ├── classifier.py
│   │   ├── segmenter.py
│   │   └── report.py
│   ├── templates/
│   └── static/
├── temp/                    # Fichiers temporaires d'analyse
└── models_weights/          # Modèles IA (.h5, .keras)
```

## Utilisation

1. Ouvrez le tableau de bord (page d'accueil)
2. Sélectionnez une image IRM (PNG, JPG, TIF)
3. Cliquez sur **Démarrer l'analyse**
4. Consultez les résultats et téléchargez le rapport PDF

Aucune authentification ni base de données : chaque analyse est stockée temporairement dans `temp/`.

## Configuration des modèles réels

### Via l'interface web

1. Allez dans **Paramètres**
2. Indiquez le chemin ou téléversez vos modèles :
   - `detection_model.h5` — ResNet50 binaire (224×224)
   - `classification_model.h5` — ResNet50 multi-classe (299×299)
   - `segmentation_model.h5` — U-Net 2D (256×256)
3. Désactivez le **mode démo** si tous les modèles sont présents

### Via config.yaml

```yaml
models:
  detection: models_weights/detection_model.h5
  classification: models_weights/classification_model.h5
  segmentation: models_weights/segmentation_model.h5
demo_mode: false
```

### Formats supportés

- `.h5` (HDF5 Keras)
- `.keras` (format Keras natif)
- Dossier SavedModel (répertoire)

### Prétraitements attendus

| Modèle          | Entrée        | Prétraitement                          |
|-----------------|---------------|----------------------------------------|
| Détection       | 224×224×3     | Grayscale, CLAHE, normalisation [0,1] |
| Classification  | 299×299×3     | ImageNet mean subtraction              |
| Segmentation    | 256×256×3     | Normalisation min-max [0,1]            |

## Mode démo

Sans modèles réels, le système fonctionne en **mode démo** avec des prédictions simulées basées sur des heuristiques d'intensité pixel. Idéal pour tester l'interface et le pipeline.

## Notes importantes

- **Aucune base de données** : analyses éphémères, fichiers temporaires nettoyés après 24 h
- **Usage recherche uniquement** : ne remplace pas un diagnostic médical professionnel
- Les fichiers temporaires sont stockés dans `temp/<patient_id>/`

## Dépannage

| Problème | Solution |
|----------|----------|
| TensorFlow ne s'installe pas | Vérifiez Python 64 bits ; utilisez `pip install tensorflow` |
| Erreur de chargement modèle | Vérifiez le chemin dans Paramètres ou config.yaml |
| Image non lue | Formats supportés : PNG, JPG, TIF uniquement |

## Licence

Projet à usage éducatif et de recherche.
