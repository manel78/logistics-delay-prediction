"""
Fonctions utilitaires
"""

import os
from pathlib import Path
import yaml
import joblib


def get_project_root():
    """Retourne la racine du projet"""
    return Path(__file__).parent.parent


def load_config(config_path='config/config.yaml'):
    """Charge le fichier de config YAML"""
    root = get_project_root()
    with open(root / config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_model(model, filename, models_dir='models'):
    """Sauvegarde un modèle avec joblib"""
    root = get_project_root()
    models_path = root / models_dir
    models_path.mkdir(exist_ok=True)
    filepath = models_path / filename
    joblib.dump(model, filepath)
    print(f"Modèle sauvegardé: {filepath}")


def load_model(filename, models_dir='models'):
    """Charge un modèle"""
    root = get_project_root()
    filepath = root / models_dir / filename
    model = joblib.load(filepath)
    print(f"Modèle chargé: {filepath}")
    return model
