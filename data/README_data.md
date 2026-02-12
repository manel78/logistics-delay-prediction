# Documentation des données

## 📊 Description du dataset

### Données brutes (`raw/`)

Le fichier `logistics_data.csv` contient les informations suivantes :

**Variables d'entrée (features) :**
- **delivery_id** : Identifiant unique de la livraison (ex: DEL_001)
- **distance_km** : Distance parcourue en kilomètres (0 - 1000 km)
- **weight_kg** : Poids du colis en kg (0.5 - 100 kg)
- **transport_mode** : Mode de transport
  - Truck : Camion
  - Van : Camionnette
  - Bike : Vélo/moto
- **origin_city** : Ville d'origine
- **destination_city** : Ville de destination
- **day_of_week** : Jour de la semaine (0=Lundi, 6=Dimanche)
- **hour_of_day** : Heure de départ (0-23h)
- **weather_condition** : Conditions météo
  - Clear : Temps clair
  - Rain : Pluie
  - Snow : Neige
  - Fog : Brouillard
- **traffic_level** : Niveau de trafic
  - Low : Faible
  - Medium : Moyen
  - High : Élevé

**Variables cibles (targets) :**
- **is_delayed** : Retard ou non (0 = à l'heure, 1 = en retard)
- **delay_minutes** : Durée du retard en minutes (0 si pas de retard)

### Données transformées (`processed/`)

Après prétraitement, les données incluent :
- Variables catégorielles encodées (One-Hot Encoding ou Label Encoding)
- Features normalisées/standardisées
- Split train/test (80/20)
- Features engineered (interactions, ratios...)

## 📏 Taille du dataset

- **Nombre de livraisons** : 10 000
- **Période couverte** : 1 an
- **Taux de retard** : ~30% (déséquilibre de classes)

## ⚠️ Notes importantes

- Les données sont **synthétiques** (générées pour le projet)
- Elles simulent un cas d'usage réaliste de logistique urbaine
- Les patterns sont volontairement créés pour l'apprentissage