"""
Feature engineering
"""

import pandas as pd
import numpy as np


def create_interaction_features(df):
    """Crée des interactions entre features"""
    df_new = df.copy()

    # Distance × poids
    if 'distance_km' in df.columns and 'weight_kg' in df.columns:
        df_new['dist_weight_interaction'] = df['distance_km'] * df['weight_kg']
        df_new['weight_per_km'] = df['weight_kg'] / (df['distance_km'] + 1)

    print(f"Interactions créées : +{df_new.shape[1] - df.shape[1]} features")
    return df_new


def create_temporal_features(df):
    """Features temporelles"""
    df_new = df.copy()

    if 'day_of_week' in df.columns:
        df_new['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    if 'hour_of_day' in df.columns:
        df_new['is_rush_hour'] = df['hour_of_day'].apply(
            lambda x: 1 if x in [8, 9, 17, 18, 19] else 0
        )
        df_new['is_end_of_day'] = (df['hour_of_day'] >= 17).astype(int)

    print(f"Features temporelles : +{df_new.shape[1] - df.shape[1]}")
    return df_new


def create_distance_bins(df, bins=[0, 100, 300, 500, 1000]):
    """Catégories de distance"""
    df_new = df.copy()

    if 'distance_km' in df.columns:
        labels = ['very_short', 'short', 'medium', 'long']
        df_new['distance_category'] = pd.cut(df['distance_km'], bins=bins, labels=labels)
        df_new['distance_category'] = df_new['distance_category'].astype(str)

    print("Catégories distance OK")
    return df_new


def engineer_all_features(df):
    """Pipeline complet"""
    print("=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    df_eng = df.copy()
    df_eng = create_interaction_features(df_eng)
    df_eng = create_temporal_features(df_eng)
    df_eng = create_distance_bins(df_eng)

    print(f"\nTotal : {df_eng.shape[1]} features")
    return df_eng


if __name__ == "__main__":
    from src.data_processing import load_data

    df = load_data()
    df_eng = engineer_all_features(df)

    new_cols = set(df_eng.columns) - set(df.columns)
    print(f"\nNouvelles colonnes : {', '.join(new_cols)}")
