"""
Évaluation des modèles
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import cross_val_score, StratifiedKFold


def calculate_metrics(y_true, y_pred, y_pred_proba):
    """Calcule les métriques"""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_pred_proba)
    }


def print_metrics(metrics, model_name="Model"):
    """Affiche les métriques"""
    print(f"\n{'=' * 50}")
    print(f"{model_name}")
    print(f"{'=' * 50}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-Score  : {metrics['f1']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")


def plot_confusion_matrix(y_true, y_pred, model_name="Model"):
    """Matrice de confusion"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Prédit')
    plt.ylabel('Réel')
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true, y_pred_proba, model_name="Model"):
    """Courbe ROC"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'AUC = {auc:.3f}', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC - {model_name}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def evaluate_model(model, X_test, y_test, model_name="Model", verbose=True):
    """Évalue un modèle"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)

    if verbose:
        print_metrics(metrics, model_name)
        print(f"\nConfusion matrix :\n{confusion_matrix(y_test, y_pred)}")

    return metrics


def cross_validate_model(model, X, y, cv=5, scoring='f1'):
    """Cross-validation"""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring=scoring, n_jobs=-1)

    print(f"\nCV {cv}-fold ({scoring}) :")
    print(f"  Scores : {scores}")
    print(f"  Moyenne : {scores.mean():.4f} ± {scores.std():.4f}")

    return {'scores': scores, 'mean': scores.mean(), 'std': scores.std()}


def compare_models(models, X_test, y_test):
    """Compare plusieurs modèles"""
    results = {}

    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test, name, verbose=False)
        results[name] = metrics

    df = pd.DataFrame(results).T

    print("\n" + "=" * 50)
    print("COMPARAISON")
    print("=" * 50)
    print(df.round(4))

    return df


if __name__ == "__main__":
    from src.data_processing import preprocess_pipeline
    from src.modeling import train_all_models

    data = preprocess_pipeline()
    models = train_all_models(data['X_train'], data['y_train'])
    results = compare_models(models, data['X_test'], data['y_test'])
