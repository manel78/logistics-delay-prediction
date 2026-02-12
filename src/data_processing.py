"""
Chargement et preprocessing des données
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path


def load_data(filepath='data/raw/logistics_data.csv'):
    """Charge le dataset CSV"""
    df = pd.read_csv(filepath)
    print(f"Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df


def prepare_features_target(df, drop_cols=['is_delayed', 'delay_minutes', 'delivery_id']):
    """Sépare X et y"""
    X = df.drop(drop_cols, axis=1)
    y = df['is_delayed']

    print(f"Features (X) : {X.shape}")
    print(f"Target (y) : {y.shape}")

    return X, y


def encode_categorical_features(X, cat_features=None):
    """Encode les variables catégorielles (One-Hot)"""
    if cat_features is None:
        cat_features = ['transport_mode', 'origin_city', 'destination_city',
                        'weather_condition', 'traffic_level']

    X_encoded = pd.get_dummies(X, columns=cat_features, drop_first=True)

    print(f"Encodage OK : {X_encoded.shape[1]} features (avant : {X.shape[1]})")

    return X_encoded


def split_train_test(X, y, test_size=0.2, random_state=42, stratify=True):
    """Split train/test stratifié"""
    stratify_param = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_param
    )

    print(f"Split : train {X_train.shape[0]}, test {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test


def normalize_features(X_train, X_test, num_features=None):
    """Normalise les features numériques"""
    if num_features is None:
        num_features = ['distance_km', 'weight_kg', 'day_of_week', 'hour_of_day']

    # Colonnes numériques présentes
    num_cols = [col for col in X_train.columns if any(feat in col for feat in num_features)]

    scaler = StandardScaler()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

    print(f"Normalisation de {len(num_cols)} features")

    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(filepath='data/raw/logistics_data.csv',
                        test_size=0.2,
                        random_state=42):
    """Pipeline complet de preprocessing"""
    print("=" * 60)
    print("PREPROCESSING PIPELINE")
    print("=" * 60)

    df = load_data(filepath)
    X, y = prepare_features_target(df)
    X_encoded = encode_categorical_features(X)
    X_train, X_test, y_train, y_test = split_train_test(
        X_encoded, y, test_size=test_size, random_state=random_state
    )
    X_train_scaled, X_test_scaled, scaler = normalize_features(X_train, X_test)

    print("\nPreprocessing terminé")

    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': X_train_scaled.columns.tolist()
    }


if __name__ == "__main__":
    data = preprocess_pipeline()
    print(f"\nDonnées préparées : {data['X_train'].shape}")
