"""
Génération de données synthétiques pour le projet
"""

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)
N_SAMPLES = 10000

# Listes de valeurs possibles
CITIES = ['Paris', 'Lyon', 'Marseille', 'Toulouse', 'Nice', 'Nantes', 'Bordeaux', 'Lille']
TRANSPORT_MODES = ['Truck', 'Van', 'Bike']
WEATHER_CONDITIONS = ['Clear', 'Rain', 'Snow', 'Fog']
TRAFFIC_LEVELS = ['Low', 'Medium', 'High']


def generate_logistics_data(n_samples=10000):
    """Génère un dataset de livraisons synthétiques"""

    print(f"Génération de {n_samples} livraisons...")

    data = []

    for i in range(n_samples):
        delivery_id = f"DEL_{str(i + 1).zfill(5)}"

        # Distance et poids avec distributions réalistes
        distance_km = np.random.exponential(150) + np.random.uniform(5, 50)
        distance_km = min(distance_km, 1000)

        weight_kg = np.random.lognormal(2, 1)
        weight_kg = np.clip(weight_kg, 0.5, 100)

        # Mode de transport (dépend distance et poids)
        if distance_km < 50 and weight_kg < 10:
            transport_mode = np.random.choice(['Bike', 'Van'], p=[0.6, 0.4])
        elif distance_km < 200:
            transport_mode = np.random.choice(['Van', 'Truck'], p=[0.7, 0.3])
        else:
            transport_mode = np.random.choice(['Van', 'Truck'], p=[0.2, 0.8])

        # Villes
        origin_city = np.random.choice(CITIES)
        destination_city = np.random.choice([c for c in CITIES if c != origin_city])

        # Temporalité
        day_of_week = np.random.randint(0, 7)
        hour_of_day = np.random.randint(6, 20)

        # Météo (plus de pluie en semaine)
        if day_of_week < 5:
            weather_condition = np.random.choice(WEATHER_CONDITIONS, p=[0.5, 0.3, 0.1, 0.1])
        else:
            weather_condition = np.random.choice(WEATHER_CONDITIONS, p=[0.7, 0.2, 0.05, 0.05])

        # Trafic (dépend heure et jour)
        if hour_of_day in [8, 9, 17, 18, 19] and day_of_week < 5:
            traffic_level = np.random.choice(TRAFFIC_LEVELS, p=[0.1, 0.3, 0.6])
        elif day_of_week >= 5:
            traffic_level = np.random.choice(TRAFFIC_LEVELS, p=[0.5, 0.3, 0.2])
        else:
            traffic_level = np.random.choice(TRAFFIC_LEVELS, p=[0.4, 0.4, 0.2])

        # Calcul retard basé sur les facteurs
        delay_prob = 0.1

        if distance_km > 500:
            delay_prob += 0.15
        elif distance_km > 300:
            delay_prob += 0.08

        if weight_kg > 50:
            delay_prob += 0.10
        elif weight_kg > 30:
            delay_prob += 0.05

        if transport_mode == 'Bike':
            delay_prob += 0.05
        elif transport_mode == 'Truck':
            delay_prob += 0.10

        if weather_condition == 'Rain':
            delay_prob += 0.15
        elif weather_condition == 'Snow':
            delay_prob += 0.30
        elif weather_condition == 'Fog':
            delay_prob += 0.20

        if traffic_level == 'Medium':
            delay_prob += 0.10
        elif traffic_level == 'High':
            delay_prob += 0.25

        if day_of_week in [4, 5]: delay_prob += 0.08
        if hour_of_day >= 17: delay_prob += 0.10

        delay_prob = np.clip(delay_prob, 0, 0.8)

        is_delayed = 1 if np.random.random() < delay_prob else 0

        if is_delayed:
            base_delay = np.random.exponential(30)
            if distance_km > 500: base_delay *= 1.5
            if weather_condition in ['Snow', 'Fog']: base_delay *= 1.8
            if traffic_level == 'High': base_delay *= 1.4
            delay_minutes = int(np.clip(base_delay, 5, 300))
        else:
            delay_minutes = 0

        data.append({
            'delivery_id': delivery_id,
            'distance_km': round(distance_km, 2),
            'weight_kg': round(weight_kg, 2),
            'transport_mode': transport_mode,
            'origin_city': origin_city,
            'destination_city': destination_city,
            'day_of_week': day_of_week,
            'hour_of_day': hour_of_day,
            'weather_condition': weather_condition,
            'traffic_level': traffic_level,
            'is_delayed': is_delayed,
            'delay_minutes': delay_minutes
        })

    df = pd.DataFrame(data)

    print(f"Dataset généré: {n_samples} lignes")
    print(f"Taux de retard: {df['is_delayed'].mean() * 100:.1f}%")

    return df


if __name__ == "__main__":
    df = generate_logistics_data(N_SAMPLES)

    # Sauvegarde
    output_path = 'data/raw/logistics_data.csv'
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Données sauvegardées: {output_path}")
    print("\nAperçu:")
    print(df.head())