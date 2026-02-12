"""
Explicabilité avec SHAP
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


def create_shap_explainer(model, X_sample):
    """Crée un SHAP explainer"""
    explainer = shap.TreeExplainer(model)
    print(f"SHAP explainer créé ({len(X_sample)} échantillons)")
    return explainer


def compute_shap_values(explainer, X):
    """Calcule les SHAP values"""
    shap_values = explainer.shap_values(X)
    print(f"SHAP values calculées : {shap_values.shape}")
    return shap_values


def plot_shap_summary(shap_values, X, plot_type='dot'):
    """Summary plot"""
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X, plot_type=plot_type, show=False)
    plt.title(f"SHAP Summary ({plot_type})", fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_shap_dependence(shap_values, X, feature):
    """Dependence plot pour une feature"""
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(feature, shap_values, X, show=False)
    plt.title(f"SHAP - {feature}", fontsize=14)
    plt.tight_layout()
    plt.show()


def get_feature_importance_shap(shap_values, X):
    """Feature importance avec SHAP"""
    importance = pd.DataFrame({
        'feature': X.columns,
        'importance': np.abs(shap_values).mean(axis=0)
    }).sort_values('importance', ascending=False)

    return importance


def explain_prediction(explainer, X, idx):
    """Explique une prédiction (waterfall)"""
    shap_values = explainer.shap_values(X)

    explanation = shap.Explanation(
        values=shap_values[idx],
        base_values=explainer.expected_value,
        data=X.iloc[idx].values,
        feature_names=X.columns.tolist()
    )

    plt.figure(figsize=(12, 8))
    shap.waterfall_plot(explanation, show=False)
    plt.title(f"Explication prédiction #{idx}", fontsize=14)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    from src.data_processing import preprocess_pipeline
    from src.modeling import train_xgboost

    data = preprocess_pipeline()
    model = train_xgboost(data['X_train'], data['y_train'])

    X_sample = data['X_test'].sample(n=100, random_state=42)

    explainer = create_shap_explainer(model, X_sample)
    shap_values = compute_shap_values(explainer, X_sample)

    importance = get_feature_importance_shap(shap_values, X_sample)
    print("\nTop features :")
    print(importance.head(10))
