"""
Script 3: Entraînement de plusieurs modèles de Machine Learning
Ce script entraîne et compare différents algorithmes
"""

import numpy as np
import pandas as pd
import pickle
import time
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

print("="*70)
print("ENTRAÎNEMENT DES MODÈLES")
print("="*70)

# 1. Chargement des données préparées
print("\n1. CHARGEMENT DES DONNÉES PRÉPARÉES")
print("-"*70)
X_train = np.load('X_train_prepared.npy')
X_test = np.load('X_test_prepared.npy')
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')
print(f"✓ X_train: {X_train.shape}")
print(f"✓ X_test: {X_test.shape}")
print(f"✓ y_train: {y_train.shape}")
print(f"✓ y_test: {y_test.shape}")

# 2. Définition des modèles à tester
print("\n2. DÉFINITION DES MODÈLES")
print("-"*70)
models = {
    'Régression Linéaire': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=1.0),
    'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
    'KNN': KNeighborsRegressor(n_neighbors=5),
    'SVR': SVR(kernel='rbf', C=1.0)
}
print(f"✓ {len(models)} modèles définis")
for i, name in enumerate(models.keys(), 1):
    print(f"  {i}. {name}")

# 3. Entraînement et évaluation des modèles
print("\n3. ENTRAÎNEMENT ET ÉVALUATION DES MODÈLES")
print("-"*70)

results = []

for name, model in models.items():
    print(f"\n► Entraînement: {name}")
    
    # Mesurer le temps d'entraînement
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Prédictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calcul des métriques pour l'ensemble d'entraînement
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    
    # Calcul des métriques pour l'ensemble de test
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Stocker les résultats
    results.append({
        'Modèle': name,
        'Train RMSE': train_rmse,
        'Test RMSE': test_rmse,
        'Train MAE': train_mae,
        'Test MAE': test_mae,
        'Train R²': train_r2,
        'Test R²': test_r2,
        'Temps (s)': training_time
    })
    
    print(f"  ✓ Entraîné en {training_time:.2f}s")
    print(f"    - Train RMSE: ${train_rmse:,.2f}")
    print(f"    - Test RMSE: ${test_rmse:,.2f}")
    print(f"    - Test R²: {test_r2:.4f}")

# 4. Création du tableau récapitulatif
print("\n4. TABLEAU RÉCAPITULATIF DES PERFORMANCES")
print("-"*70)
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('Test RMSE')
print(results_df.to_string(index=False))

# 5. Sauvegarde des résultats
print("\n5. SAUVEGARDE DES RÉSULTATS")
print("-"*70)
results_df.to_csv('resultats_modeles.csv', index=False)
print("✓ Résultats sauvegardés dans 'resultats_modeles.csv'")

# 6. Identification du meilleur modèle
print("\n6. MEILLEUR MODÈLE")
print("-"*70)
best_model_name = results_df.iloc[0]['Modèle']
best_model = models[best_model_name]
print(f"✓ Meilleur modèle: {best_model_name}")
print(f"  - Test RMSE: ${results_df.iloc[0]['Test RMSE']:,.2f}")
print(f"  - Test R²: {results_df.iloc[0]['Test R²']:.4f}")

# Sauvegarder le meilleur modèle
with open('meilleur_modele.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print(f"✓ Meilleur modèle sauvegardé dans 'meilleur_modele.pkl'")

# 7. Visualisations
print("\n7. CRÉATION DES VISUALISATIONS")
print("-"*70)

# Figure 1: Comparaison des RMSE
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Graphique 1: RMSE de test
ax1 = axes[0, 0]
models_sorted = results_df.sort_values('Test RMSE')
bars = ax1.barh(range(len(models_sorted)), models_sorted['Test RMSE'], color='steelblue')
ax1.set_yticks(range(len(models_sorted)))
ax1.set_yticklabels(models_sorted['Modèle'])
ax1.set_xlabel('RMSE ($)')
ax1.set_title('Comparaison des RMSE sur l\'ensemble de test', fontweight='bold')
ax1.grid(True, alpha=0.3, axis='x')
# Ajouter les valeurs sur les barres
for i, (bar, val) in enumerate(zip(bars, models_sorted['Test RMSE'])):
    ax1.text(val, i, f' ${val:,.0f}', va='center', fontsize=9)

# Graphique 2: Score R² de test
ax2 = axes[0, 1]
models_sorted_r2 = results_df.sort_values('Test R²', ascending=False)
bars = ax2.barh(range(len(models_sorted_r2)), models_sorted_r2['Test R²'], color='coral')
ax2.set_yticks(range(len(models_sorted_r2)))
ax2.set_yticklabels(models_sorted_r2['Modèle'])
ax2.set_xlabel('Score R²')
ax2.set_title('Comparaison des scores R² sur l\'ensemble de test', fontweight='bold')
ax2.grid(True, alpha=0.3, axis='x')
ax2.set_xlim(0, 1)
# Ajouter les valeurs sur les barres
for i, (bar, val) in enumerate(zip(bars, models_sorted_r2['Test R²'])):
    ax2.text(val, i, f' {val:.3f}', va='center', fontsize=9)

# Graphique 3: Comparaison Train vs Test RMSE (overfitting)
ax3 = axes[1, 0]
x_pos = np.arange(len(results_df))
width = 0.35
ax3.bar(x_pos - width/2, results_df['Train RMSE'], width, label='Train', alpha=0.8, color='lightblue')
ax3.bar(x_pos + width/2, results_df['Test RMSE'], width, label='Test', alpha=0.8, color='lightcoral')
ax3.set_xlabel('Modèles')
ax3.set_ylabel('RMSE ($)')
ax3.set_title('Comparaison Train vs Test RMSE (détection overfitting)', fontweight='bold')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(results_df['Modèle'], rotation=45, ha='right')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# Graphique 4: Temps d'entraînement
ax4 = axes[1, 1]
models_sorted_time = results_df.sort_values('Temps (s)')
bars = ax4.barh(range(len(models_sorted_time)), models_sorted_time['Temps (s)'], color='lightgreen')
ax4.set_yticks(range(len(models_sorted_time)))
ax4.set_yticklabels(models_sorted_time['Modèle'])
ax4.set_xlabel('Temps d\'entraînement (secondes)')
ax4.set_title('Temps d\'entraînement des modèles', fontweight='bold')
ax4.grid(True, alpha=0.3, axis='x')
# Ajouter les valeurs sur les barres
for i, (bar, val) in enumerate(zip(bars, models_sorted_time['Temps (s)'])):
    ax4.text(val, i, f' {val:.2f}s', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('comparaison_modeles.png', dpi=300, bbox_inches='tight')
print("✓ Graphiques sauvegardés dans 'comparaison_modeles.png'")

# Figure 2: Prédictions vs Valeurs réelles (meilleur modèle)
plt.figure(figsize=(12, 5))

# Prédictions du meilleur modèle
y_test_pred_best = best_model.predict(X_test)

plt.subplot(1, 2, 1)
plt.scatter(y_test, y_test_pred_best, alpha=0.5, s=20)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Valeurs réelles ($)')
plt.ylabel('Prédictions ($)')
plt.title(f'Prédictions vs Réalité - {best_model_name}', fontweight='bold')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
residuals = y_test - y_test_pred_best
plt.scatter(y_test_pred_best, residuals, alpha=0.5, s=20)
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.xlabel('Prédictions ($)')
plt.ylabel('Résidus ($)')
plt.title(f'Analyse des résidus - {best_model_name}', fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('predictions_meilleur_modele.png', dpi=300, bbox_inches='tight')
print("✓ Analyse du meilleur modèle sauvegardée dans 'predictions_meilleur_modele.png'")

print("\n" + "="*70)
print("ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
print("="*70)
print("\nFichiers générés:")
print("  - resultats_modeles.csv")
print("  - meilleur_modele.pkl")
print("  - comparaison_modeles.png")
print("  - predictions_meilleur_modele.png")
