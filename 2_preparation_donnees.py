"""
Script 2: Préparation et nettoyage des données
Ce script prépare les données pour l'entraînement du modèle
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle

print("="*70)
print("PRÉPARATION DES DONNÉES")
print("="*70)

# 1. Chargement des données
print("\n1. CHARGEMENT DES DONNÉES")
print("-"*70)
df = pd.read_csv('1553768847-housing.csv')
print(f"✓ Dataset chargé: {df.shape[0]} lignes, {df.shape[1]} colonnes")

# 2. Séparation des features et de la cible
print("\n2. SÉPARATION DES FEATURES ET DE LA CIBLE")
print("-"*70)
X = df.drop('median_house_value', axis=1)
y = df['median_house_value']
print(f"✓ Features (X): {X.shape}")
print(f"✓ Cible (y): {y.shape}")

# 3. Création de nouvelles features (Feature Engineering)
print("\n3. CRÉATION DE NOUVELLES FEATURES")
print("-"*70)
X['rooms_per_household'] = X['total_rooms'] / X['households']
X['bedrooms_per_room'] = X['total_bedrooms'] / X['total_rooms']
X['population_per_household'] = X['population'] / X['households']
print("✓ Nouvelles features créées:")
print("  - rooms_per_household (chambres par ménage)")
print("  - bedrooms_per_room (chambres à coucher par pièce)")
print("  - population_per_household (population par ménage)")

# Remplacer les valeurs infinies par NaN
X.replace([np.inf, -np.inf], np.nan, inplace=True)

# 4. Identification des colonnes numériques et catégorielles
print("\n4. IDENTIFICATION DES TYPES DE COLONNES")
print("-"*70)
numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()
print(f"✓ Features numériques ({len(numerical_features)}): {numerical_features}")
print(f"✓ Features catégorielles ({len(categorical_features)}): {categorical_features}")

# 5. Division en ensembles d'entraînement et de test
print("\n5. DIVISION DES DONNÉES")
print("-"*70)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"✓ Ensemble d'entraînement: {X_train.shape[0]} exemples")
print(f"✓ Ensemble de test: {X_test.shape[0]} exemples")
print(f"✓ Ratio: {X_train.shape[0]/(X_train.shape[0]+X_test.shape[0])*100:.1f}% train / {X_test.shape[0]/(X_train.shape[0]+X_test.shape[0])*100:.1f}% test")

# 6. Création des pipelines de prétraitement
print("\n6. CRÉATION DES PIPELINES DE PRÉTRAITEMENT")
print("-"*70)

# Pipeline pour les features numériques
numerical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),  # Remplir les valeurs manquantes
    ('scaler', StandardScaler())  # Standardisation
])
print("✓ Pipeline numérique créé:")
print("  - Imputation des valeurs manquantes (médiane)")
print("  - Standardisation (moyenne=0, écart-type=1)")

# Pipeline pour les features catégorielles
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
print("✓ Pipeline catégoriel créé:")
print("  - Imputation des valeurs manquantes (constante)")
print("  - One-Hot Encoding")

# Combinaison des pipelines
preprocessor = ColumnTransformer([
    ('num', numerical_pipeline, numerical_features),
    ('cat', categorical_pipeline, categorical_features)
])

# 7. Application des transformations
print("\n7. APPLICATION DES TRANSFORMATIONS")
print("-"*70)
X_train_prepared = preprocessor.fit_transform(X_train)
X_test_prepared = preprocessor.transform(X_test)
print(f"✓ X_train transformé: {X_train_prepared.shape}")
print(f"✓ X_test transformé: {X_test_prepared.shape}")

# 8. Obtention des noms des features après transformation
print("\n8. FEATURES APRÈS TRANSFORMATION")
print("-"*70)
# Récupérer les noms de features numériques
num_feature_names = numerical_features

# Récupérer les noms de features catégorielles après one-hot encoding
cat_feature_names = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_features)

# Combiner tous les noms
all_feature_names = list(num_feature_names) + list(cat_feature_names)
print(f"✓ Nombre total de features après transformation: {len(all_feature_names)}")
print(f"✓ Features numériques: {len(num_feature_names)}")
print(f"✓ Features catégorielles (après encoding): {len(cat_feature_names)}")
print(f"\nNoms des features catégorielles après encoding:")
for i, name in enumerate(cat_feature_names, 1):
    print(f"  {i}. {name}")

# 9. Sauvegarde des données préparées et du preprocessor
print("\n9. SAUVEGARDE DES DONNÉES")
print("-"*70)

# Sauvegarder les données préparées
np.save('X_train_prepared.npy', X_train_prepared)
np.save('X_test_prepared.npy', X_test_prepared)
np.save('y_train.npy', y_train.values)
np.save('y_test.npy', y_test.values)
print("✓ Données préparées sauvegardées (.npy)")

# Sauvegarder le preprocessor
with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)
print("✓ Preprocessor sauvegardé (preprocessor.pkl)")

# Sauvegarder les noms des features
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(all_feature_names, f)
print("✓ Noms des features sauvegardés (feature_names.pkl)")

# 10. Statistiques finales
print("\n10. STATISTIQUES FINALES")
print("-"*70)
print(f"Prix minimum: ${y_train.min():,.2f}")
print(f"Prix maximum: ${y_train.max():,.2f}")
print(f"Prix moyen: ${y_train.mean():,.2f}")
print(f"Prix médian: ${y_train.median():,.2f}")
print(f"Écart-type: ${y_train.std():,.2f}")

print("\n" + "="*70)
print("PRÉPARATION DES DONNÉES TERMINÉE AVEC SUCCÈS!")
print("="*70)
print("\nFichiers générés:")
print("  - X_train_prepared.npy")
print("  - X_test_prepared.npy")
print("  - y_train.npy")
print("  - y_test.npy")
print("  - preprocessor.pkl")
print("  - feature_names.pkl")
