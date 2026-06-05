# 🚀 Guide de Démarrage Rapide

## Installation et Configuration

### 1. Activer l'environnement virtuel

```bash
# Sur Windows
sklearn-env\Scripts\activate

# Sur macOS/Linux
source sklearn-env/bin/activate
```

### 2. Vérifier les packages installés

```bash
pip list
```

Si des packages manquent :

```bash
pip install -r requirements.txt
```

## 🎯 Utilisation Rapide

### Option A : Utiliser le script principal (Recommandé)

```bash
python run_all.py
```

Ce script offre un menu interactif avec plusieurs options :
- Exécuter tout le pipeline complet
- Exécuter des étapes individuelles
- Lancer le mode prédiction interactive

### Option B : Exécuter les scripts manuellement

#### Étape 1 : Explorer les données (5 secondes)

```bash
python 1_exploration_donnees.py
```

**Résultats :**
- Statistiques détaillées du dataset
- Graphiques de distribution et corrélation
- Fichiers : `exploration_donnees.png`, `matrice_correlation.png`

#### Étape 2 : Préparer les données (5 secondes)

```bash
python 2_preparation_donnees.py
```

**Résultats :**
- Division train/test (80/20)
- Création de nouvelles features
- Normalisation et encodage
- Fichiers : `X_train_prepared.npy`, `X_test_prepared.npy`, etc.

#### Étape 3 : Entraîner les modèles (30-60 secondes)

```bash
python 3_entrainement_modeles.py
```

**Résultats :**
- 8 modèles entraînés et comparés
- Tableau de performances
- Fichiers : `resultats_modeles.csv`, `comparaison_modeles.png`

#### Étape 4 : Optimiser le meilleur modèle (10-30 minutes)

```bash
python 4_optimisation_modele.py
```

**⚠️ Attention : Cette étape est la plus longue !**

**Résultats :**
- Modèle optimisé avec GridSearchCV
- Importance des features
- Fichiers : `modele_optimise.pkl`, `optimisation_modele.png`

#### Étape 5 : Faire des prédictions

```bash
python 5_prediction_interactive.py
```

**Utilisation :**
- Mode interactif pour prédire les prix
- Entrez les caractéristiques d'une maison
- Obtenez une estimation instantanée

## 📊 Comprendre les Résultats

### Métriques Principales

- **RMSE (Root Mean Squared Error)** : Erreur moyenne en dollars
  - Plus bas = meilleur
  - Typique : ~50,000 $

- **R² Score** : Qualité de la prédiction (0 à 1)
  - Plus proche de 1 = meilleur
  - Typique : ~0.80 - 0.84

- **MAE (Mean Absolute Error)** : Erreur absolue moyenne
  - Plus bas = meilleur
  - Typique : ~35,000 $

### Interpréter les Graphiques

#### exploration_donnees.png
- Distribution des prix des maisons
- Carte géographique (longitude/latitude vs prix)
- Distribution par proximité océan

#### matrice_correlation.png
- Corrélations entre toutes les variables
- Rouge = corrélation positive forte
- Bleu = corrélation négative forte

#### comparaison_modeles.png
- Performance de chaque modèle
- Comparaison Train vs Test (détection overfitting)
- Temps d'entraînement

#### optimisation_modele.png
- Amélioration après optimisation
- Features les plus importantes
- Analyse des prédictions

## 🔍 Exemples de Prédiction

### Exemple 1 : Maison de luxe près de la baie

```python
Longitude: -122.23
Latitude: 37.88
Âge: 41 ans
Pièces totales: 880
Chambres: 129
Population: 322
Ménages: 126
Revenu médian: $83,252 (8.3252)
Proximité: NEAR BAY

➜ Prix prédit: ~$450,000
```

### Exemple 2 : Maison modeste intérieure

```python
Longitude: -119.56
Latitude: 37.88
Âge: 15 ans
Pièces totales: 1200
Chambres: 300
Population: 850
Ménages: 280
Revenu médian: $25,000 (2.5)
Proximité: INLAND

➜ Prix prédit: ~$120,000
```

## 🛠️ Résolution de Problèmes

### Erreur : "Module not found"

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Erreur : "File not found: 1553768847-housing.csv"

Assurez-vous d'être dans le bon répertoire :

```bash
cd C:\Users\SMART\Documents\entrainement-ia-scikit-learn
```

### L'optimisation est trop longue

Vous pouvez modifier la grille de recherche dans `4_optimisation_modele.py` :

```python
param_grid = {
    'n_estimators': [100, 200],  # Réduire le nombre d'options
    'max_depth': [10, 20],
    # ...
}
```

### Manque de mémoire

Réduisez la taille du dataset dans les scripts :

```python
df = df.sample(n=10000, random_state=42)  # Utiliser seulement 10k lignes
```

## 📈 Améliorer les Performances

### 1. Ajouter plus de features

Dans `2_preparation_donnees.py` :

```python
X['distance_to_coast'] = np.sqrt(X['longitude']**2 + X['latitude']**2)
X['rooms_ratio'] = X['total_rooms'] / X['population']
```

### 2. Tester d'autres modèles

Dans `3_entrainement_modeles.py` :

```python
from sklearn.ensemble import ExtraTreesRegressor, AdaBoostRegressor

models = {
    'Extra Trees': ExtraTreesRegressor(n_estimators=100),
    'AdaBoost': AdaBoostRegressor(n_estimators=100),
}
```

### 3. Optimiser plus d'hyperparamètres

Dans `4_optimisation_modele.py` :

```python
param_grid = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [5, 10, 20, 30, None],
    'criterion': ['squared_error', 'absolute_error'],
    # ...
}
```

## 🎓 Prochaines Étapes

1. **Comprendre chaque script** : Lisez le code avec les commentaires
2. **Expérimenter** : Modifiez les paramètres et observez les changements
3. **Visualiser** : Regardez tous les graphiques générés
4. **Comparer** : Testez différents modèles et configurations
5. **Approfondir** : Explorez la documentation scikit-learn

## 📚 Ressources Utiles

- **Documentation scikit-learn** : https://scikit-learn.org/stable/
- **Tutoriels Machine Learning** : https://scikit-learn.org/stable/tutorial/index.html
- **Cheat Sheet Python** : https://www.datacamp.com/cheat-sheet/python-for-data-science-a-cheat-sheet-for-beginners

## 💡 Astuces

- **Sauvegardez vos résultats** : Tous les fichiers .pkl, .npy et .png sont importants
- **Prenez des notes** : Documentez vos expériences et résultats
- **Comparez les métriques** : Gardez un tableau Excel de vos différents tests
- **Soyez patient** : L'optimisation peut prendre du temps mais vaut le coup !

---

**Besoin d'aide ?** Consultez le README.md principal pour plus de détails !
