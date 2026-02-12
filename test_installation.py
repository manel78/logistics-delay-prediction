"""
Script de test pour vérifier l'installation des bibliothèques
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import shap

print("✅ Toutes les bibliothèques sont installées !")
print(f"Pandas version: {pd.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"Scikit-learn importé avec succès")
print(f"XGBoost version: {xgb.__version__}")
print(f"SHAP version: {shap.__version__}")

# Test rapide
data = pd.DataFrame({
    'A': [1, 2, 3],
    'B': [4, 5, 6]
})
print("\n📊 Test Pandas :")
print(data)