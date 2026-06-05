# 📚 Notes Pédagogiques - Comprendre le Machine Learning

## 🎯 Objectifs d'Apprentissage

Ce projet vous permet d'apprendre :

1. **Le pipeline complet d'un projet ML** de bout en bout
2. **L'exploration et la visualisation** de données
3. **Le preprocessing** et la préparation des données
4. **L'entraînement et la comparaison** de modèles
5. **L'optimisation** des hyperparamètres
6. **L'évaluation** et l'interprétation des résultats

---

## 📊 Concepts Clés Expliqués

### 1. Régression vs Classification

**Ce projet utilise la RÉGRESSION** car nous prédisons une valeur continue (le prix).

- **Régression** : Prédire une valeur numérique continue
  - Exemples : prix, température, âge
  - Notre cas : prédire le prix d'une maison

- **Classification** : Prédire une catégorie/classe
  - Exemples : spam/non-spam, chat/chien
  - Métriques différentes : accuracy, precision, recall

### 2. Train/Test Split

**Pourquoi diviser les données ?**

```
Données totales (20,640)
    │
    ├─► Train (80% = 16,512)  ← On entraîne le modèle ici
    │
    └─► Test (20% = 4,128)    ← On évalue la performance ici
```

**Règle d'or** : Ne JAMAIS utiliser les données de test pour l'entraînement !

**Analogie** : C'est comme étudier avec des exercices (train) puis passer un examen avec de nouvelles questions (test).

### 3. Feature Engineering

**Créer de nouvelles features à partir des existantes**

Exemple dans notre projet :

```python
# Feature simple
rooms_per_household = total_rooms / households

# Interprétation : Nombre moyen de pièces par ménage
# Plus cette valeur est élevée → logements plus spacieux → prix plus élevé
```

**Pourquoi c'est important ?**
- Le modèle apprend mieux avec des features pertinentes
- Peut améliorer significativement les performances
- Nécessite de la créativité et une compréhension du domaine

### 4. Imputation des Valeurs Manquantes

**Le problème** : Certaines valeurs sont manquantes (NaN)

**Solutions courantes** :

| Stratégie | Quand l'utiliser | Exemple |
|-----------|------------------|---------|
| **Médiane** | Features numériques avec outliers | total_bedrooms |
| **Moyenne** | Features numériques normalement distribuées | age |
| **Mode** | Features catégorielles | couleur, type |
| **Constante** | Créer une catégorie "manquant" | -1, "missing" |

**Notre choix** : Médiane pour les numériques (robuste aux outliers)

### 5. Standardisation (Scaling)

**Pourquoi standardiser ?**

Avant standardisation :
```
median_income: 0.5 à 15 (échelle de 0-15)
total_rooms: 2 à 39,320 (échelle de 0-40,000)
```

Après standardisation :
```
median_income: -2.5 à 3.2 (moyenne=0, écart-type=1)
total_rooms: -2.8 à 4.1 (moyenne=0, écart-type=1)
```

**Avantages** :
- Les modèles convergent plus vite
- Évite que les grandes valeurs dominent
- Nécessaire pour KNN, SVM, régression linéaire

**Attention** : Ne pas standardiser les arbres de décision (ils s'en fichent !)

### 6. One-Hot Encoding

**Transformer les variables catégorielles en nombres**

Avant :
```
ocean_proximity = "NEAR BAY"
```

Après :
```
ocean_proximity_NEAR BAY = 1
ocean_proximity_INLAND = 0
ocean_proximity_NEAR OCEAN = 0
ocean_proximity_<1H OCEAN = 0
ocean_proximity_ISLAND = 0
```

**Pourquoi ?** Les algorithmes ne comprennent que les nombres !

---

## 🤖 Algorithmes Utilisés

### 1. Régression Linéaire

**Le plus simple : tracer une ligne droite**

```
Prix = a₁ × feature₁ + a₂ × feature₂ + ... + b
```

**Avantages** :
- ✅ Très rapide
- ✅ Facile à interpréter
- ✅ Bon pour les relations linéaires

**Inconvénients** :
- ❌ Ne capture pas les relations complexes
- ❌ Sensible aux outliers
- ❌ Suppose une relation linéaire

**Quand l'utiliser** : Baseline simple, relations linéaires évidentes

### 2. Ridge & Lasso (Régression Régularisée)

**Ridge et Lasso = Régression linéaire + pénalité**

- **Ridge (L2)** : Réduit tous les coefficients
- **Lasso (L1)** : Met certains coefficients à zéro (sélection de features)

**Avantages** :
- ✅ Réduit l'overfitting
- ✅ Lasso fait de la sélection de features automatique
- ✅ Bon pour beaucoup de features corrélées

**Hyperparamètre clé** : alpha (plus alpha est grand, plus la pénalité est forte)

### 3. Decision Tree (Arbre de Décision)

**Pose des questions successives**

```
Revenu médian > 5.0 ?
    ├─ Oui → Près de l'océan ?
    │         ├─ Oui → Prix = 350,000$
    │         └─ Non → Prix = 220,000$
    └─ Non → Prix = 150,000$
```

**Avantages** :
- ✅ Très intuitif et visuel
- ✅ Pas besoin de standardisation
- ✅ Gère les non-linéarités
- ✅ Importance des features

**Inconvénients** :
- ❌ Tendance à l'overfitting
- ❌ Instable (un peu de données change beaucoup l'arbre)

### 4. Random Forest (Forêt Aléatoire)

**Combine plusieurs arbres de décision**

```
Arbre 1 → Prédiction 1 = 200k$
Arbre 2 → Prédiction 2 = 210k$
Arbre 3 → Prédiction 3 = 195k$
...
Arbre 100 → Prédiction 100 = 205k$

Prédiction finale = Moyenne = 202k$
```

**Avantages** :
- ✅ Très performant sur beaucoup de problèmes
- ✅ Robuste à l'overfitting
- ✅ Gère bien les données bruitées
- ✅ Importance des features fiable

**Inconvénients** :
- ❌ Plus lent qu'un seul arbre
- ❌ Moins interprétable
- ❌ Peut être gourmand en mémoire

**Hyperparamètres clés** :
- `n_estimators` : nombre d'arbres (plus = mieux, mais plus lent)
- `max_depth` : profondeur maximale (limite l'overfitting)
- `min_samples_split` : min samples pour créer un split

### 5. Gradient Boosting

**Construit des arbres séquentiellement pour corriger les erreurs**

```
Arbre 1 : Prédiction initiale
Arbre 2 : Corrige les erreurs de l'arbre 1
Arbre 3 : Corrige les erreurs des arbres 1+2
...
```

**Avantages** :
- ✅ Souvent le plus performant
- ✅ Très flexible
- ✅ Capture les patterns complexes

**Inconvénients** :
- ❌ Plus long à entraîner
- ❌ Plus sensible à l'overfitting
- ❌ Nécessite un tuning minutieux

**Variantes populaires** : XGBoost, LightGBM, CatBoost

### 6. K-Nearest Neighbors (KNN)

**"Dis-moi qui sont tes voisins, je te dirai qui tu es"**

```
Pour prédire le prix d'une maison :
1. Trouver les k maisons les plus similaires
2. Faire la moyenne de leurs prix
```

**Avantages** :
- ✅ Très simple conceptuellement
- ✅ Pas besoin d'entraînement
- ✅ S'adapte aux nouvelles données

**Inconvénients** :
- ❌ Très lent en prédiction
- ❌ Sensible à l'échelle des features
- ❌ Curse of dimensionality (mal avec beaucoup de features)

**Hyperparamètre clé** : k (nombre de voisins, typiquement 3-10)

### 7. Support Vector Regression (SVR)

**Trouve un "tube" qui contient le maximum de points**

**Avantages** :
- ✅ Bon pour les données à moyenne dimension
- ✅ Robuste aux outliers (avec le bon paramètre)
- ✅ Peut capturer des relations non-linéaires

**Inconvénients** :
- ❌ Lent sur de grandes datasets
- ❌ Nécessite une standardisation
- ❌ Difficile à tuner

---

## 📊 Métriques d'Évaluation

### 1. RMSE (Root Mean Squared Error)

**Formule** : √(Σ(prédiction - réel)² / n)

```python
# Exemple
Réel:        [200k, 300k, 150k]
Prédit:      [210k, 290k, 160k]
Erreurs:     [10k,  10k,  10k]
Erreurs²:    [100M, 100M, 100M]
MSE:         100M
RMSE:        √100M = 10k$
```

**Interprétation** : En moyenne, nos prédictions sont à ±10,000$ du prix réel

**Caractéristiques** :
- Pénalise fortement les grandes erreurs (à cause du carré)
- Même unité que la variable cible (dollars)
- Plus sensible aux outliers que MAE

### 2. MAE (Mean Absolute Error)

**Formule** : Σ|prédiction - réel| / n

```python
# Exemple
Réel:        [200k, 300k, 150k]
Prédit:      [210k, 290k, 160k]
Erreurs:     |10k|, |10k|, |10k|
MAE:         (10k + 10k + 10k) / 3 = 10k$
```

**Interprétation** : L'erreur absolue moyenne est de 10,000$

**Caractéristiques** :
- Plus robuste aux outliers que RMSE
- Facile à interpréter
- Toutes les erreurs ont le même poids

### 3. R² Score (Coefficient de Détermination)

**Formule** : 1 - (SS_res / SS_tot)

**Interprétation** :
- R² = 1.0 → Prédiction parfaite
- R² = 0.8 → Le modèle explique 80% de la variance
- R² = 0.0 → Le modèle ne fait pas mieux qu'une moyenne simple
- R² < 0 → Le modèle est pire qu'une moyenne (très mauvais !)

**Exemple** :
```
R² = 0.82
→ Notre modèle explique 82% de la variabilité des prix
→ 18% reste inexpliqué (autres facteurs non capturés)
```

### Quelle Métrique Choisir ?

| Métrique | Avantages | Inconvénients | Quand l'utiliser |
|----------|-----------|---------------|------------------|
| **RMSE** | Pénalise les grosses erreurs | Sensible aux outliers | Quand les grosses erreurs sont inacceptables |
| **MAE** | Facile à interpréter, robuste | Toutes erreurs égales | Quand toutes les erreurs comptent pareil |
| **R²** | Indépendant de l'échelle | Peut être trompeur | Pour comparer différents modèles |

---

## 🎯 Overfitting vs Underfitting

### Underfitting (Sous-apprentissage)

**Symptômes** :
- Train RMSE élevé
- Test RMSE élevé
- R² faible sur train et test

**Cause** : Le modèle est trop simple

**Solution** :
- Utiliser un modèle plus complexe
- Ajouter plus de features
- Réduire la régularisation

**Analogie** : Étudier superficiellement → mauvaises notes partout

### Overfitting (Sur-apprentissage)

**Symptômes** :
- Train RMSE très faible
- Test RMSE élevé
- Grand écart entre train et test

**Cause** : Le modèle mémorise les données au lieu d'apprendre

**Solution** :
- Simplifier le modèle (réduire max_depth, etc.)
- Ajouter plus de données
- Augmenter la régularisation
- Utiliser la validation croisée

**Analogie** : Mémoriser les réponses par cœur → échec sur de nouvelles questions

### Le Sweet Spot (Bon Ajustement)

```
       Complexité du modèle
            │
Erreur      │     ╱╲
            │    ╱  ╲
            │   ╱    ╲  ← Underfitting
            │  ╱      ╲
            │ ╱  🎯    ╲ ← Overfitting
            │╱  Optimal ╲
            └──────────────→
```

**Objectif** : Trouver le bon équilibre !

---

## 🔧 GridSearchCV Expliqué

### Qu'est-ce que c'est ?

**Recherche exhaustive des meilleurs hyperparamètres**

```python
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20]
}

# GridSearch teste toutes les combinaisons :
Combinaison 1: n_estimators=100, max_depth=10
Combinaison 2: n_estimators=100, max_depth=20
Combinaison 3: n_estimators=200, max_depth=10
Combinaison 4: n_estimators=200, max_depth=20
```

### Validation Croisée (Cross-Validation)

**Principe** : Diviser les données d'entraînement en plusieurs plis

```
CV à 5 plis:

Pli 1: [Test] [Train] [Train] [Train] [Train]
Pli 2: [Train] [Test] [Train] [Train] [Train]
Pli 3: [Train] [Train] [Test] [Train] [Train]
Pli 4: [Train] [Train] [Train] [Test] [Train]
Pli 5: [Train] [Train] [Train] [Train] [Test]

→ Score final = moyenne des 5 scores
```

**Avantages** :
- Utilise toutes les données pour train ET validation
- Estimation plus robuste de la performance
- Réduit le risque de chance/malchance

### Coût Computationnel

```
Temps total = n_combinaisons × n_plis × temps_1_entraînement

Exemple:
- 96 combinaisons
- 5 plis
- 10 secondes par entraînement
→ 96 × 5 × 10 = 4,800 secondes = 80 minutes
```

**Astuce** : Commencez avec une petite grille pour tester !

---

## 💡 Conseils Pratiques

### 1. Workflow Recommandé

```
1. Explorer les données (1_exploration_donnees.py)
   ↓
2. Comprendre les features et la cible
   ↓
3. Préparer les données (2_preparation_donnees.py)
   ↓
4. Essayer plusieurs modèles simples (3_entrainement_modeles.py)
   ↓
5. Choisir les 2-3 meilleurs
   ↓
6. Optimiser avec GridSearch (4_optimisation_modele.py)
   ↓
7. Valider sur le test set
   ↓
8. Analyser les erreurs et itérer
```

### 2. Debugging Checklist

Si vos résultats sont mauvais :

- [ ] Vérifier les valeurs manquantes
- [ ] Vérifier les outliers
- [ ] Vérifier l'échelle des features
- [ ] Regarder la distribution de la cible
- [ ] Vérifier les corrélations
- [ ] Essayer du feature engineering
- [ ] Augmenter/réduire la complexité du modèle

### 3. Bonnes Pratiques

**DO** ✅ :
- Toujours utiliser un random_state fixe (reproductibilité)
- Sauvegarder vos modèles et résultats
- Documenter vos expériences
- Visualiser vos données et résultats
- Utiliser la validation croisée

**DON'T** ❌ :
- Ne pas toucher aux données de test avant la fin
- Ne pas optimiser sur le test set
- Ne pas ignorer l'overfitting
- Ne pas oublier de standardiser
- Ne pas faire confiance aveuglément aux métriques

---

## 🚀 Pour Aller Plus Loin

### Techniques Avancées à Explorer

1. **Feature Engineering Avancé**
   - Polynômes (x², x³)
   - Interactions (x₁ × x₂)
   - Transformations (log, sqrt)

2. **Ensemble Methods**
   - Stacking : Combiner plusieurs modèles
   - Blending : Moyenne pondérée de modèles
   - Voting : Vote majoritaire/moyenné

3. **Algorithmes Modernes**
   - XGBoost : Gradient Boosting optimisé
   - LightGBM : Plus rapide que XGBoost
   - CatBoost : Gère bien les features catégorielles

4. **Tuning Avancé**
   - RandomizedSearchCV : Plus rapide que Grid
   - Bayesian Optimization : Plus intelligent
   - Optuna : Framework moderne d'optimisation

5. **Interprétabilité**
   - SHAP values : Explication des prédictions
   - LIME : Explication locale
   - Partial Dependence Plots

### Ressources Recommandées

**Livres** :
- "Hands-On Machine Learning" - Aurélien Géron
- "Python Machine Learning" - Sebastian Raschka

**Cours en ligne** :
- Andrew Ng - Machine Learning (Coursera)
- Fast.ai - Practical Deep Learning

**Documentation** :
- scikit-learn.org
- kaggle.com (compétitions et notebooks)

---

**Bon apprentissage ! 🎓🚀**
