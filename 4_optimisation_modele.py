"""
Script 4: Optimisation du meilleur modèle avec GridSearchCV
Ce script optimise les hyperparamètres du meilleur modèle
"""

import numpy as np
import pickle
import time
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import matplotlib.pyplot as plt

print("="*70)
print("OPTIMISATION DU MODÈLE")
print("="*70)

# 1. Chargement des données
print("\n1. CHARGEMENT DES DONNÉES")
print("-"*70)
X_train = np.load('X_train_prepared.npy')
X_test = np.load('X_test_prepared.npy')
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')
print(f"✓ Données chargées")

# 2. Modèle de base
print("\n2. MODÈLE DE BASE (RANDOM FOREST)")
print("-"*70)
base_model = RandomForestRegressor(random_state=42, n_jobs=-1)
base_model.fit(X_train, y_train)
y_pred_base = base_model.predict(X_test)
base_rmse = np.sqrt(mean_squared_error(y_test, y_pred_base))
base_r2 = r2_score(y_test, y_pred_base)
print(f"✓ RMSE de base: ${base_rmse:,.2f}")
print(f"✓ R² de base: {base_r2:.4f}")

# 3. Définition de la grille d'hyperparamètres
print("\n3. DÉFINITION DE LA GRILLE D'HYPERPARAMÈTRES")
print("-"*70)
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}
print("✓ Grille définie:")
for param, values in param_grid.items():
    print(f"  - {param}: {values}")

total_combinations = 1
for values in param_grid.values():
    total_combinations *= len(values)
print(f"\n✓ Nombre total de combinaisons: {total_combinations}")

# 4. GridSearchCV
print("\n4. RECHERCHE PAR GRILLE (GridSearchCV)")
print("-"*70)
print("⏳ Cette étape peut prendre plusieurs minutes...")

rf_model = RandomForestRegressor(random_state=42, n_jobs=-1)
grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid,
    cv=5,  # Validation croisée à 5 plis
    scoring='neg_mean_squared_error',
    verbose=1,
    n_jobs=-1
)

start_time = time.time()
grid_search.fit(X_train, y_train)
training_time = time.time() - start_time

print(f"\n✓ Recherche terminée en {training_time/60:.2f} minutes")

# 5. Meilleurs paramètres
print("\n5. MEILLEURS HYPERPARAMÈTRES")
print("-"*70)
print("✓ Paramètres optimaux trouvés:")
for param, value in grid_search.best_params_.items():
    print(f"  - {param}: {value}")

# 6. Évaluation du modèle optimisé
print("\n6. ÉVALUATION DU MODÈLE OPTIMISÉ")
print("-"*70)
best_model = grid_search.best_estimator_
y_pred_optimized = best_model.predict(X_test)

optimized_rmse = np.sqrt(mean_squared_error(y_test, y_pred_optimized))
optimized_mae = mean_absolute_error(y_test, y_pred_optimized)
optimized_r2 = r2_score(y_test, y_pred_optimized)

print(f"✓ RMSE: ${optimized_rmse:,.2f}")
print(f"✓ MAE: ${optimized_mae:,.2f}")
print(f"✓ R²: {optimized_r2:.4f}")

# 7. Comparaison avant/après optimisation
print("\n7. COMPARAISON AVANT/APRÈS OPTIMISATION")
print("-"*70)
improvement_rmse = ((base_rmse - optimized_rmse) / base_rmse) * 100
improvement_r2 = ((optimized_r2 - base_r2) / base_r2) * 100

comparison_df = pd.DataFrame({
    'Métrique': ['RMSE ($)', 'R²'],
    'Modèle de base': [f'${base_rmse:,.2f}', f'{base_r2:.4f}'],
    'Modèle optimisé': [f'${optimized_rmse:,.2f}', f'{optimized_r2:.4f}'],
    'Amélioration (%)': [f'{improvement_rmse:.2f}%', f'{improvement_r2:.2f}%']
})
print(comparison_df.to_string(index=False))

# 8. Validation croisée
print("\n8. VALIDATION CROISÉE (5-FOLD)")
print("-"*70)
cv_scores = cross_val_score(
    best_model, X_train, y_train,
    cv=5,
    scoring='neg_mean_squared_error',
    n_jobs=-1
)
cv_rmse_scores = np.sqrt(-cv_scores)
print(f"✓ RMSE moyen (CV): ${cv_rmse_scores.mean():,.2f}")
print(f"✓ Écart-type (CV): ${cv_rmse_scores.std():,.2f}")
print(f"✓ Min: ${cv_rmse_scores.min():,.2f}")
print(f"✓ Max: ${cv_rmse_scores.max():,.2f}")

# 9. Importance des features
print("\n9. IMPORTANCE DES FEATURES")
print("-"*70)
with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)

print("✓ Top 10 features les plus importantes:")
print(feature_importance.head(10).to_string(index=False))

# 10. Sauvegarde du modèle optimisé
print("\n10. SAUVEGARDE DU MODÈLE OPTIMISÉ")
print("-"*70)
with open('modele_optimise.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("✓ Modèle optimisé sauvegardé dans 'modele_optimise.pkl'")

# Sauvegarder les résultats de la grille
results_grid = pd.DataFrame(grid_search.cv_results_)
results_grid.to_csv('grid_search_results.csv', index=False)
print("✓ Résultats de la grille sauvegardés dans 'grid_search_results.csv'")

# 11. Visualisations
print("\n11. CRÉATION DES VISUALISATIONS")
print("-"*70)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Graphique 1: Comparaison des performances
ax1 = axes[0, 0]
metrics = ['RMSE', 'R²']
base_values = [base_rmse, base_r2]
optimized_values = [optimized_rmse, optimized_r2]
x_pos = np.arange(len(metrics))
width = 0.35
ax1.bar(x_pos - width/2, base_values, width, label='Base', alpha=0.8)
ax1.bar(x_pos + width/2, optimized_values, width, label='Optimisé', alpha=0.8)
ax1.set_ylabel('Valeur')
ax1.set_title('Comparaison Modèle de Base vs Optimisé', fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(metrics)
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')

# Graphique 2: Top 15 features importantes
ax2 = axes[0, 1]
top_features = feature_importance.head(15)
ax2.barh(range(len(top_features)), top_features['importance'], color='steelblue')
ax2.set_yticks(range(len(top_features)))
ax2.set_yticklabels(top_features['feature'])
ax2.set_xlabel('Importance')
ax2.set_title('Top 15 Features les Plus Importantes', fontweight='bold')
ax2.grid(True, alpha=0.3, axis='x')
ax2.invert_yaxis()

# Graphique 3: Prédictions vs Réalité
ax3 = axes[1, 0]
ax3.scatter(y_test, y_pred_optimized, alpha=0.5, s=20)
ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax3.set_xlabel('Valeurs réelles ($)')
ax3.set_ylabel('Prédictions ($)')
ax3.set_title('Prédictions vs Réalité (Modèle Optimisé)', fontweight='bold')
ax3.grid(True, alpha=0.3)

# Graphique 4: Distribution des résidus
ax4 = axes[1, 1]
residuals = y_test - y_pred_optimized
ax4.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
ax4.axvline(x=0, color='r', linestyle='--', lw=2)
ax4.set_xlabel('Résidus ($)')
ax4.set_ylabel('Fréquence')
ax4.set_title('Distribution des Résidus', fontweight='bold')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('optimisation_modele.png', dpi=300, bbox_inches='tight')
print("✓ Visualisations sauvegardées dans 'optimisation_modele.png'")

# Graphique additionnel: Importance cumulée
plt.figure(figsize=(12, 6))
cumsum_importance = feature_importance['importance'].cumsum()
plt.plot(range(len(cumsum_importance)), cumsum_importance, linewidth=2)
plt.axhline(y=0.95, color='r', linestyle='--', label='95% importance')
plt.xlabel('Nombre de features')
plt.ylabel('Importance cumulée')
plt.title('Importance Cumulée des Features', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('importance_cumulee.png', dpi=300, bbox_inches='tight')
print("✓ Importance cumulée sauvegardée dans 'importance_cumulee.png'")

print("\n" + "="*70)
print("OPTIMISATION TERMINÉE AVEC SUCCÈS!")
print("="*70)
print("\nFichiers générés:")
print("  - modele_optimise.pkl")
print("  - grid_search_results.csv")
print("  - optimisation_modele.png")
print("  - importance_cumulee.png")
