"""
Entraînement et prédiction
"""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib
from pathlib import Path


def train_dummy_classifier(X_train, y_train, strategy='stratified'):
    """Baseline : Dummy Classifier"""
    model = DummyClassifier(strategy=strategy, random_state=42)
    model.fit(X_train, y_train)
    print("Dummy Classifier OK")
    return model


def train_logistic_regression(X_train, y_train, max_iter=1000, class_weight='balanced'):
    """Régression logistique"""
    model = LogisticRegression(
        max_iter=max_iter,
        random_state=42,
        class_weight=class_weight
    )
    model.fit(X_train, y_train)
    print("Logistic Regression OK")
    return model


def train_random_forest(X_train, y_train, n_estimators=100, max_depth=10,
                        class_weight='balanced'):
    """Random Forest"""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=5,
        random_state=42,
        class_weight=class_weight,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("Random Forest OK")
    return model


def train_xgboost(X_train, y_train, n_estimators=100, max_depth=6,
                  learning_rate=0.1, scale_pos_weight=None):
    """XGBoost"""
    # Calculer scale_pos_weight si besoin
    if scale_pos_weight is None:
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    print(f"XGBoost OK (scale_pos_weight={scale_pos_weight:.2f})")
    return model


def train_all_models(X_train, y_train):
    """Entraîne tous les modèles"""
    print("=" * 60)
    print("ENTRAÎNEMENT")
    print("=" * 60)

    models = {}
    models['Dummy'] = train_dummy_classifier(X_train, y_train)
    models['LogReg'] = train_logistic_regression(X_train, y_train)
    models['RF'] = train_random_forest(X_train, y_train)
    models['XGB'] = train_xgboost(X_train, y_train)

    print(f"\n{len(models)} modèles entraînés")
    return models


def save_model(model, filename, models_dir='models'):
    """Sauvegarde un modèle"""
    models_path = Path(models_dir)
    models_path.mkdir(exist_ok=True)
    filepath = models_path / filename
    joblib.dump(model, filepath)
    print(f"Sauvegardé : {filepath}")


def load_model(filename, models_dir='models'):
    """Charge un modèle"""
    filepath = Path(models_dir) / filename
    model = joblib.load(filepath)
    print(f"Chargé : {filepath}")
    return model


if __name__ == "__main__":
    from src.data_processing import preprocess_pipeline

    data = preprocess_pipeline()
    models = train_all_models(data['X_train'], data['y_train'])
    print(f"\nModèles : {list(models.keys())}")
