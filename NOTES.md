# Notes de développement

## Contexte du projet


Objectif : créer un système de prédiction des retards logistiques avec explicabilité.

Idée de départ : les entreprises de livraison perdent beaucoup d'argent à cause des retards imprévus. Si on peut prédire ces retards à l'avance, elles peuvent agir (prévenir le client, changer l'itinéraire, etc.).

Stack choisie : Python, scikit-learn, XGBoost, SHAP pour l'explicabilité.

---


### 10/02/2025 - projet

**Fait :**
- Création de la structure du projet (dossiers data, notebooks, src, models, outputs)
- Installation des bibliothèques (pandas, numpy, sklearn, xgboost, shap, etc.)
- Génération du dataset synthétique (10 000 livraisons)

**Observations :**
- Dataset généré avec ~40% de retards (un peu plus que prévu initialement)
- Bonne distribution des features (distance, poids, météo, trafic)
- Pas de valeurs manquantes (normal, données synthétiques)

**Problèmes rencontrés :**
- Pb d'installation de pandas au début → résolu en configurant le bon interpréteur Python dans PyCharm
- Hésitation sur le taux de retard à générer : 30% ou 40% ? Opté pour ~40% pour avoir un déséquilibre réaliste mais pas extrême

**Prochaine étape :**
- EDA (analyse exploratoire)

---

### 10/02/2025 (après-midi) - EDA terminée

**Fait :**
- Notebook 01 : Analyse exploratoire complète
- Visualisations des distributions (distance, poids, météo, trafic)
- Analyse de la variable cible (retards)
- Corrélations entre variables

**Découvertes intéressantes :**
- Distance : forte corrélation avec les retards (logique)
- Météo : neige et brouillard = gros impact (+30-40% de retards)
- Trafic élevé : impact significatif aussi
- Patterns temporels : plus de retards en fin de journée (17h-20h) et vendredi/samedi
- Poids : impact plus faible que prévu

**Graphiques créés :**
- Distributions distance/poids
- Taux de retard par météo, trafic, mode de transport
- Heatmap de corrélations
- Patterns temporels (jour de la semaine, heure)

**Notes pour la modélisation :**
-  Déséquilibre de classes (60% à l'heure, 40% en retard) → faudra gérer ça
- Distance et météo semblent être les features les plus importantes
- Possible interaction distance × météo à tester

---

### 11/02/2025 - Modélisation

**Fait :**
- Notebook 02 : Preprocessing et modélisation
- Encodage des variables catégorielles (One-Hot)
- Split train/test (80/20, stratifié)
- Normalisation des features numériques

**Modèles testés :**
1. Dummy Classifier (baseline) : ~50% accuracy → comme prévu
2. Logistic Regression : 74% accuracy, pas mal pour un modèle linéaire
3. Random Forest : 82% accuracy, bon résultat
4. XGBoost : 85% accuracy, **meilleur modèle**

**Métriques (XGBoost) :**
- Accuracy : 0.85
- Precision : 0.82
- Recall : 0.80
- F1-Score : 0.81
- ROC-AUC : 0.89

**Gestion du déséquilibre :**
- Testé `class_weight='balanced'` pour LogReg et RF
- Utilisé `scale_pos_weight` pour XGBoost (ratio ~1.5)
- Nette amélioration du recall (détection des retards)

**Cross-validation (5-fold) :**
- XGBoost : F1 moyen = 0.80 ± 0.02 → stable, bon signe

**Feature importance (XGBoost) :**
Top 3 :
1. Distance
2. Weather_condition_Snow
3. Traffic_level_High

→ Cohérent avec l'EDA !

**Problèmes rencontrés :**
- Au début, oublié de normaliser les features → LogReg ne convergeait pas
- Essayé SMOTE pour le déséquilibre mais pas d'amélioration vs class_weight, donc gardé class_weight (plus simple)

**Modèle sauvegardé :**
- `models/xgboost_model.pkl`
- `models/scaler.pkl`
- `models/feature_names.pkl`

---

### 11/02/2025 (soir) - Explicabilité avec SHAP

**Fait :**
- Notebook 03 : Explicabilité des prédictions
- Utilisation de SHAP (TreeExplainer pour XGBoost)
- Summary plots, dependence plots, waterfall plots

**Insights SHAP :**
- Confirme les feature importance natives de XGBoost
- Distance > 500 km → gros impact positif sur retard
- Neige : impact très fort (+0.3 en SHAP values)
- Trafic élevé : impact modéré mais constant

**Analyse de cas individuels :**
- Cas à haut risque (85% retard) : distance 600km + neige + trafic élevé
- Cas à faible risque (12% retard) : distance 30km + beau temps + trafic faible
- Les explications sont cohérentes et compréhensibles

**Analyse par segments :**
- Météo neige : 65% de risque moyen
- Météo claire : 25% de risque moyen
- Distance >500km : 55% de risque moyen
- Distance <100km : 18% de risque moyen

**Recommandations opérationnelles :**
1. Surveiller les livraisons longue distance + mauvaise météo
2. Éviter les départs en fin de journée si possible
3. Privilégier vélos/vans pour courtes distances urbaines
4. Alerter automatiquement si risque > 60%

**Graphiques sauvegardés :**
- Summary plot
- Feature importance SHAP
- Dependence plots (distance, poids, heure)
- Waterfall plots (cas haut/faible risque)

---

### 12/02/2025 - Code modulaire (src/)

**Fait :**
- Création des modules Python réutilisables dans `src/`
- `data_processing.py` : chargement, preprocessing, split, normalisation
- `feature_engineering.py` : création de features (interactions, temporelles)
- `modeling.py` : entraînement des modèles
- `evaluation.py` : métriques, visualisations
- `explainability.py` : SHAP, interprétation

**Pourquoi c'est important :**
- Code réutilisable (pas besoin de copier-coller des notebooks)
- Plus facile à maintenir
- Permet une mise en production éventuelle
- Montre une démarche professionnelle

**Problèmes rencontrés :**
- Imports relatifs : erreur au début avec `from data_processing import ...`
- Résolu en utilisant `from src.data_processing import ...`
- Maintenant les modules sont testables individuellement

**Tests effectués :**
- `python -m src.modeling` → OK
- `python -m src.data_processing` → OK
- Tous les modules fonctionnent

---

## Idées / Questions

### Features supplémentaires à tester (si temps) :
- [ ] Interaction distance × météo (multiplicative)
- [ ] Ratio poids/distance
- [ ] Flag "weekend" (binaire)
- [ ] Flag "heure de pointe" (binaire)
- [ ] Catégories de distance (0-100, 100-300, 300-500, 500+)

### Améliorations potentielles :
- [ ] Tester LightGBM (alternative à XGBoost, parfois plus rapide)
- [ ] Grid Search pour optimiser les hyperparamètres de XGBoost
- [ ] Prédiction de la durée du retard (régression) en plus du binaire
- [ ] Dashboard interactif (Streamlit ou Flask)

### Questions en suspens :
- Faut-il normaliser pour Random Forest et XGBoost ? (théoriquement non, mais j'ai gardé pour homogénéité)
- OneHot vs LabelEncoding pour les catégorielles ? → OneHot choisi pour l'interprétabilité
- Seuil de décision optimal ? Actuellement 0.5, mais peut-être ajuster selon coût métier (faux positifs vs faux négatifs)

---

## Problèmes rencontrés et solutions

### 1. Installation de pandas (début)
**Problème :** `ModuleNotFoundError: No module named 'pandas'`
**Cause :** PyCharm utilisait le mauvais interpréteur Python
**Solution :** Configuré le bon environnement virtuel dans Settings > Python Interpreter

### 2. Logistic Regression ne converge pas
**Problème :** Warning "ConvergenceWarning: lbfgs failed to converge"
**Cause :** Features non normalisées
**Solution :** Ajout de StandardScaler sur distance et poids

### 3. Déséquilibre de classes
**Problème :** Modèle prédit toujours "pas de retard" (biais vers classe majoritaire)
**Cause :** 60% à l'heure vs 40% en retard
**Solutions testées :**
- SMOTE (oversampling) → pas d'amélioration significative
- `class_weight='balanced'` → meilleur résultat, gardé
- `scale_pos_weight` pour XGBoost → fonctionne bien

### 4. Imports relatifs dans src/
**Problème :** `ModuleNotFoundError` quand on exécute les fichiers Python de src/
**Cause :** Import relatif mal configuré
**Solution :** Utiliser `from src.module import ...` et exécuter avec `python -m src.module`

### 5. SHAP lent sur le dataset complet
**Problème :** Calcul SHAP prend trop de temps (>10 min)
**Cause :** 2000 échantillons test
**Solution :** Échantillon aléatoire de 500 lignes pour SHAP → beaucoup plus rapide, résultats similaires

---

## Résultats finaux

### Meilleur modèle : XGBoost

**Performance (test set) :**
- Accuracy : 85.2%
- Precision : 82.1%
- Recall : 79.8%
- F1-Score : 80.9%
- ROC-AUC : 0.89

**Stabilité (cross-validation 5-fold) :**
- F1 moyen : 0.80 ± 0.02
- Modèle stable, pas d'overfitting détecté

### Top 3 features importantes (SHAP) :
1. **Distance** : Impact croissant et non-linéaire (seuil ~300km)
2. **Météo neige** : +35% de risque en moyenne
3. **Trafic élevé** : +20% de risque en moyenne

### Recommandations opérationnelles :
- Seuil d'alerte : 60% de probabilité de retard
- Sur l'échantillon test : ~25% des livraisons à surveiller
- Actions : prévenir client, ajuster itinéraire, décaler heure de départ

---

## Limites et perspectives

### Limites du projet :
- Données synthétiques (pas de vraies données d'entreprise)
- Patterns volontairement simplifiés
- Ne prend pas en compte :
  - Données temps réel (trafic actuel, météo minute par minute)
  - Historique du chauffeur
  - État du véhicule
  - Événements exceptionnels (manifestations, accidents)

### Perspectives d'amélioration :
- Intégration données externes (API météo, API trafic)
- Prédiction multi-horizon (retard à J+1, J+3, J+7)
- Modèle de régression pour estimer la durée du retard
- Déploiement en production (API Flask/FastAPI)
- Dashboard temps réel pour dispatchers
- Extension à d'autres modes de transport (maritime, aérien)

### Si déployé en entreprise :
- Monitoring continu des performances (drift detection)
- Réentraînement régulier (ex: tous les mois)
- A/B testing pour mesurer l'impact réel
- Feedback loop : intégrer les retours opérationnels

---

## Timeline du projet

- **Jour 1 (10/02)** : Setup + génération données + EDA
- **Jour 2 (11/02)** : Modélisation + Explicabilité
- **Jour 3 (12/02)** : Code modulaire + documentation

---

## Ressources consultées

- Documentation scikit-learn : https://scikit-learn.org/
- Documentation XGBoost : https://xgboost.readthedocs.io/
- SHAP documentation : https://shap.readthedocs.io/
- Article "Handling Imbalanced Datasets" (blog Towards Data Science)
- Tutoriel validation croisée (sklearn user guide)

---

## Notes pour la présentation

**Points forts à mettre en avant :**
- Pipeline complet de bout en bout (EDA → Modélisation → Explicabilité)
- Rigueur méthodologique (validation croisée, gestion déséquilibre)
- Explicabilité (pas une boîte noire, SHAP)
- Code structuré et réutilisable (modules Python)
- Cas d'usage réel en entreprise

**Ce qui pourrait être amélioré :**
- Données réelles (vs synthétiques)
- Feature engineering plus poussé
- Optimisation des hyperparamètres (Grid Search)
- Déploiement (API)

**Questions attendues :**
- Pourquoi XGBoost vs autres modèles ? → Meilleur compromis performance/explicabilité
- Pourquoi pas de deep learning ? → Données tabulaires, pas besoin, modèles à arbres meilleurs
- Comment gérer le déséquilibre ? → class_weight et scale_pos_weight
- SHAP c'est quoi ? → Méthode basée théorie des jeux pour expliquer prédictions
