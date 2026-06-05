"""
Fichier de configuration pour le projet d'entraînement IA
Modifiez ces paramètres pour personnaliser votre entraînement
"""

# ============================================================================
# CONFIGURATION DES DONNÉES
# ============================================================================

# Ratio de division train/test (0.2 = 20% test, 80% train)
TEST_SIZE = 0.2

# Graine aléatoire pour la reproductibilité (utilisez toujours la même valeur)
RANDOM_STATE = 42

# Nombre maximum de lignes à charger (None = toutes les lignes)
# Utilisez une valeur plus petite pour des tests rapides (ex: 5000)
MAX_ROWS = None

# ============================================================================
# CONFIGURATION DES MODÈLES
# ============================================================================

# Nombre de jobs pour le traitement parallèle (-1 = tous les CPU disponibles)
N_JOBS = -1

# Modèles à entraîner dans le script 3
# Commentez les modèles que vous ne voulez pas tester
MODELES_A_TESTER = [
    'Régression Linéaire',
    'Ridge Regression',
    'Lasso Regression',
    'Decision Tree',
    'Random Forest',
    'Gradient Boosting',
    'KNN',
    'SVR'
]

# ============================================================================
# CONFIGURATION RANDOM FOREST (par défaut)
# ============================================================================

RF_N_ESTIMATORS = 100      # Nombre d'arbres
RF_MAX_DEPTH = 10          # Profondeur maximale (None = illimitée)
RF_MIN_SAMPLES_SPLIT = 2   # Min samples pour split
RF_MIN_SAMPLES_LEAF = 1    # Min samples par feuille

# ============================================================================
# CONFIGURATION GRIDSEARCH (optimisation)
# ============================================================================

# Nombre de plis pour la validation croisée
CV_FOLDS = 5

# Grille d'hyperparamètres pour Random Forest
# ATTENTION: Plus de valeurs = temps d'exécution plus long
PARAM_GRID = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

# Grille simplifiée pour tests rapides (décommentez pour l'utiliser)
# PARAM_GRID = {
#     'n_estimators': [50, 100],
#     'max_depth': [10, 20],
#     'min_samples_split': [2, 5],
#     'min_samples_leaf': [1, 2],
#     'max_features': ['sqrt']
# }

# ============================================================================
# CONFIGURATION DES VISUALISATIONS
# ============================================================================

# Résolution des images (DPI)
FIGURE_DPI = 300

# Taille des figures (largeur, hauteur) en pouces
FIGURE_SIZE_LARGE = (15, 10)
FIGURE_SIZE_MEDIUM = (12, 6)
FIGURE_SIZE_SMALL = (10, 5)

# Style des graphiques ('whitegrid', 'darkgrid', 'white', 'dark', 'ticks')
PLOT_STYLE = 'whitegrid'

# Palette de couleurs ('deep', 'muted', 'bright', 'pastel', 'dark', 'colorblind')
COLOR_PALETTE = 'deep'

# ============================================================================
# CONFIGURATION DES FEATURES
# ============================================================================

# Features à créer lors du feature engineering
CREATE_FEATURES = {
    'rooms_per_household': True,
    'bedrooms_per_room': True,
    'population_per_household': True
}

# Stratégie d'imputation pour les valeurs manquantes
# Options: 'mean', 'median', 'most_frequent', 'constant'
IMPUTATION_STRATEGY_NUMERIC = 'median'
IMPUTATION_STRATEGY_CATEGORICAL = 'constant'

# ============================================================================
# CONFIGURATION DES CHEMINS
# ============================================================================

# Nom du fichier de données
DATA_FILE = '1553768847-housing.csv'

# Dossier de sortie pour les résultats (créé automatiquement si nécessaire)
OUTPUT_DIR = 'resultats'

# ============================================================================
# CONFIGURATION AVANCÉE
# ============================================================================

# Afficher les warnings de sklearn
SHOW_WARNINGS = False

# Niveau de verbosité (0 = silencieux, 1 = normal, 2 = détaillé)
VERBOSE = 1

# Sauvegarder automatiquement les graphiques
AUTO_SAVE_PLOTS = True

# Format de sauvegarde des graphiques ('png', 'pdf', 'svg', 'jpg')
PLOT_FORMAT = 'png'

# ============================================================================
# MÉTRIQUES D'ÉVALUATION
# ============================================================================

# Métrique principale pour la sélection du meilleur modèle
# Options: 'RMSE', 'MAE', 'R2'
PRIMARY_METRIC = 'RMSE'

# Seuil de performance acceptable (en dollars pour RMSE/MAE)
ACCEPTABLE_RMSE = 60000
ACCEPTABLE_MAE = 40000
ACCEPTABLE_R2 = 0.75

# ============================================================================
# CONFIGURATION DE LA PRÉDICTION
# ============================================================================

# Marge d'erreur estimée pour les prédictions (en dollars)
PREDICTION_ERROR_MARGIN = 50000

# Valeurs par défaut pour le mode interactif
DEFAULT_VALUES = {
    'longitude': -122.23,
    'latitude': 37.88,
    'housing_median_age': 30,
    'total_rooms': 1500,
    'total_bedrooms': 300,
    'population': 800,
    'households': 280,
    'median_income': 4.0,
    'ocean_proximity': 'INLAND'
}

# ============================================================================
# MESSAGES ET TEXTES
# ============================================================================

PROJECT_TITLE = "Prédiction des Prix de l'Immobilier en Californie"
PROJECT_DESCRIPTION = "Projet éducatif de Machine Learning avec scikit-learn"
AUTHOR = "Votre Nom"

# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def print_config():
    """Affiche la configuration actuelle"""
    print("="*70)
    print("CONFIGURATION ACTUELLE")
    print("="*70)
    print(f"\nDonnées:")
    print(f"  - Test size: {TEST_SIZE*100}%")
    print(f"  - Random state: {RANDOM_STATE}")
    print(f"  - Max rows: {MAX_ROWS if MAX_ROWS else 'Toutes'}")
    
    print(f"\nModèles:")
    print(f"  - Nombre de jobs: {N_JOBS}")
    print(f"  - Modèles à tester: {len(MODELES_A_TESTER)}")
    
    print(f"\nOptimisation:")
    print(f"  - CV folds: {CV_FOLDS}")
    print(f"  - Combinaisons param_grid: ", end="")
    total = 1
    for values in PARAM_GRID.values():
        total *= len(values)
    print(total)
    
    print(f"\nVisualisation:")
    print(f"  - DPI: {FIGURE_DPI}")
    print(f"  - Style: {PLOT_STYLE}")
    print(f"  - Format: {PLOT_FORMAT}")
    print("="*70)

if __name__ == "__main__":
    print_config()
