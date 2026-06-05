# 🏠 Projet d'Entraînement IA - Prédiction des Prix de l'Immobilier

## 📋 Description

Ce projet éducatif utilise **scikit-learn** pour entraîner des modèles de Machine Learning capables de prédire les prix médians des maisons en Californie. Il démontre l'ensemble du pipeline d'un projet de Data Science, de l'exploration des données à la mise en production d'un modèle optimisé.

## 📊 Dataset

Le dataset `1553768847-housing.csv` contient des informations sur le logement en Californie avec les colonnes suivantes :

- **longitude** : Longitude de la propriété
- **latitude** : Latitude de la propriété
- **housing_median_age** : Âge médian du logement
- **total_rooms** : Nombre total de pièces
- **total_bedrooms** : Nombre total de chambres
- **population** : Population du quartier
- **households** : Nombre de ménages
- **median_income** : Revenu médian (en dizaines de milliers de dollars)
- **ocean_proximity** : Proximité de l'océan (catégoriel)
- **median_house_value** : Valeur médiane des maisons (variable cible)

## 🛠️ Installation

### Prérequis
- Python 3.8+
- Environnement virtuel (recommandé)

### Installation des dépendances

```bash
# Activer l'environnement virtuel
sklearn-env\Scripts\activate

# Installer les packages
pip install pandas numpy scikit-learn matplotlib seaborn
```

## 📁 Structure du Projet

```
entrainement-ia-scikit-learn/
│
├── 1553768847-housing.csv          # Dataset original
│
├── 1_exploration_donnees.py        # Script 1: Exploration et visualisation
├── 2_preparation_donnees.py        # Script 2: Prétraitement des données
├── 3_entrainement_modeles.py       # Script 3: Entraînement de plusieurs modèles
├── 4_optimisation_modele.py        # Script 4: Optimisation avec GridSearch
├── 5_prediction_interactive.py     # Script 5: Système de prédiction
│
├── sklearn-env/                    # Environnement virtuel
└── README.md                       # Ce fichier
```

## 🚀 Utilisation

### Étape 1: Exploration des Données

```bash
python 1_exploration_donnees.py
```

**Ce script génère :**
- Statistiques descriptives complètes
- Visualisations des distributions
- Matrice de corrélation
- Cartes géographiques des prix

**Fichiers générés :**
- `exploration_donnees.png`
- `matrice_correlation.png`

### Étape 2: Préparation des Données

```bash
python 2_preparation_donnees.py
```

**Ce script effectue :**
- Séparation train/test (80/20)
- Feature engineering (création de nouvelles features)
- Imputation des valeurs manquantes
- Standardisation des features numériques
- One-Hot Encoding des features catégorielles

**Fichiers générés :**
- `X_train_prepared.npy`
- `X_test_prepared.npy`
- `y_train.npy`
- `y_test.npy`
- `preprocessor.pkl`
- `feature_names.pkl`

### Étape 3: Entraînement des Modèles

```bash
python 3_entrainement_modeles.py
```

**Ce script entraîne 8 modèles différents :**
1. Régression Linéaire
2. Ridge Regression
3. Lasso Regression
4. Decision Tree
5. Random Forest
6. Gradient Boosting
7. K-Nearest Neighbors
8. Support Vector Regression

**Métriques évaluées :**
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score
- Temps d'entraînement

**Fichiers générés :**
- `resultats_modeles.csv`
- `meilleur_modele.pkl`
- `comparaison_modeles.png`
- `predictions_meilleur_modele.png`

### Étape 4: Optimisation du Modèle

```bash
python 4_optimisation_modele.py
```

**Ce script optimise le Random Forest avec GridSearchCV :**
- Recherche exhaustive des meilleurs hyperparamètres
- Validation croisée à 5 plis
- Analyse de l'importance des features

**Hyperparamètres optimisés :**
- `n_estimators` : Nombre d'arbres
- `max_depth` : Profondeur maximale
- `min_samples_split` : Échantillons minimums pour split
- `min_samples_leaf` : Échantillons minimums par feuille
- `max_features` : Features maximales par arbre

**Fichiers générés :**
- `modele_optimise.pkl`
- `grid_search_results.csv`
- `optimisation_modele.png`
- `importance_cumulee.png`

### Étape 5: Prédictions Interactives

```bash
python 5_prediction_interactive.py
```

**Ce script permet de :**
- Faire des prédictions sur de nouvelles données
- Utiliser le modèle en mode interactif
- Obtenir des estimations de prix avec fourchette

**Exemple d'utilisation :**
```
Longitude [-122.23]: -122.5
Latitude [37.88]: 38.0
Âge médian du logement (années) [30]: 20
Nombre total de pièces [1500]: 2000
...
```

## 📈 Résultats Attendus

### Performance Typique (Random Forest Optimisé)

- **RMSE** : ~48,000 - 52,000 $
- **MAE** : ~32,000 - 36,000 $
- **R² Score** : ~0.80 - 0.84

### Features les Plus Importantes

1. `median_income` - Revenu médian (importance majeure)
2. `longitude` / `latitude` - Localisation géographique
3. `housing_median_age` - Âge du logement
4. `ocean_proximity` - Proximité de l'océan
5. Features dérivées (rooms_per_household, etc.)

## 🎓 Concepts Éducatifs Couverts

### 1. Exploration de Données
- Statistiques descriptives
- Visualisation de données
- Analyse de corrélation
- Détection de valeurs manquantes

### 2. Prétraitement
- Feature Engineering
- Imputation de valeurs manquantes
- Normalisation/Standardisation
- Encodage de variables catégorielles
- Pipeline de transformation

### 3. Modélisation
- Régression linéaire et variantes régularisées
- Arbres de décision
- Ensembles (Random Forest, Gradient Boosting)
- Méthodes basées sur les instances (KNN)
- Support Vector Machines

### 4. Optimisation
- GridSearchCV
- Validation croisée
- Optimisation d'hyperparamètres
- Prévention du surapprentissage

### 5. Évaluation
- Métriques de régression (RMSE, MAE, R²)
- Analyse des résidus
- Importance des features
- Courbes d'apprentissage

## 🔧 Personnalisation

### Modifier les Hyperparamètres

Dans `4_optimisation_modele.py`, vous pouvez ajuster la grille de recherche :

```python
param_grid = {
    'n_estimators': [50, 100, 150],  # Modifier ces valeurs
    'max_depth': [5, 10, 15],
    # ...
}
```

### Ajouter de Nouveaux Modèles

Dans `3_entrainement_modeles.py`, ajoutez votre modèle au dictionnaire :

```python
models = {
    'Mon Modèle': MonAlgorithme(paramètres),
    # ...
}
```

### Créer de Nouvelles Features

Dans `2_preparation_donnees.py`, ajoutez vos features :

```python
X['ma_nouvelle_feature'] = X['colonne1'] / X['colonne2']
```

## 📚 Ressources Supplémentaires

- [Documentation scikit-learn](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Gallery](https://matplotlib.org/stable/gallery/index.html)
- [Seaborn Tutorial](https://seaborn.pydata.org/tutorial.html)

## ⚠️ Notes Importantes

1. **Temps d'exécution** : L'optimisation (étape 4) peut prendre 10-30 minutes selon votre machine
2. **Mémoire** : Le dataset complet nécessite ~50 MB de RAM
3. **Reproductibilité** : Tous les `random_state=42` assurent des résultats reproductibles
4. **Validation** : Utilisez toujours la validation croisée pour des estimations fiables

## 🤝 Améliorations Possibles

- [ ] Ajouter des modèles de Deep Learning (TensorFlow/PyTorch)
- [ ] Implémenter une interface web avec Flask/Streamlit
- [ ] Ajouter des techniques d'ensemble stacking
- [ ] Créer une API REST pour les prédictions
- [ ] Implémenter AutoML (TPOT, Auto-sklearn)
- [ ] Ajouter des tests de détection d'anomalies
- [ ] Créer un pipeline MLOps avec MLflow

## 📄 Licence

Ce projet est à usage éducatif uniquement.

## 👨‍💻 Auteur

Projet créé à des fins d'apprentissage du Machine Learning avec scikit-learn.

---

**Bon apprentissage ! 🚀📊🤖**
