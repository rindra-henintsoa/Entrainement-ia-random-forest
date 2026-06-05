"""
Script 5: Prédiction interactive avec le modèle optimisé
Ce script permet de faire des prédictions sur de nouvelles données
"""

import numpy as np
import pandas as pd
import pickle

print("="*70)
print("SYSTÈME DE PRÉDICTION INTERACTIVE")
print("="*70)

# 1. Chargement du modèle et du preprocessor
print("\n1. CHARGEMENT DU MODÈLE ET DU PREPROCESSOR")
print("-"*70)
with open('modele_optimise.pkl', 'rb') as f:
    model = pickle.load(f)
print("✓ Modèle optimisé chargé")

with open('preprocessor.pkl', 'rb') as f:
    preprocessor = pickle.load(f)
print("✓ Preprocessor chargé")

# 2. Fonction de prédiction
def predire_prix(longitude, latitude, housing_median_age, total_rooms, 
                 total_bedrooms, population, households, median_income, 
                 ocean_proximity):
    """
    Prédit le prix médian d'une maison basé sur ses caractéristiques
    
    Paramètres:
    -----------
    longitude : float - Longitude de la propriété
    latitude : float - Latitude de la propriété
    housing_median_age : int - Âge médian du logement
    total_rooms : int - Nombre total de pièces
    total_bedrooms : int - Nombre total de chambres
    population : int - Population du quartier
    households : int - Nombre de ménages
    median_income : float - Revenu médian (en dizaines de milliers)
    ocean_proximity : str - Proximité de l'océan (NEAR BAY, <1H OCEAN, INLAND, NEAR OCEAN, ISLAND)
    
    Retourne:
    ---------
    float : Prix prédit en dollars
    """
    # Créer un DataFrame avec les données
    data = pd.DataFrame({
        'longitude': [longitude],
        'latitude': [latitude],
        'housing_median_age': [housing_median_age],
        'total_rooms': [total_rooms],
        'total_bedrooms': [total_bedrooms],
        'population': [population],
        'households': [households],
        'median_income': [median_income],
        'ocean_proximity': [ocean_proximity]
    })
    
    # Feature engineering (comme dans le preprocessing)
    data['rooms_per_household'] = data['total_rooms'] / data['households']
    data['bedrooms_per_room'] = data['total_bedrooms'] / data['total_rooms']
    data['population_per_household'] = data['population'] / data['households']
    
    # Remplacer les valeurs infinies
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # Prétraitement
    data_prepared = preprocessor.transform(data)
    
    # Prédiction
    prediction = model.predict(data_prepared)[0]
    
    return prediction

# 3. Exemples de prédictions
print("\n2. EXEMPLES DE PRÉDICTIONS")
print("-"*70)

exemples = [
    {
        'nom': 'Maison proche de la baie (quartier aisé)',
        'longitude': -122.23,
        'latitude': 37.88,
        'housing_median_age': 41,
        'total_rooms': 880,
        'total_bedrooms': 129,
        'population': 322,
        'households': 126,
        'median_income': 8.3252,
        'ocean_proximity': 'NEAR BAY'
    },
    {
        'nom': 'Maison intérieure (quartier modeste)',
        'longitude': -119.56,
        'latitude': 37.88,
        'housing_median_age': 15,
        'total_rooms': 1200,
        'total_bedrooms': 300,
        'population': 850,
        'households': 280,
        'median_income': 2.5,
        'ocean_proximity': 'INLAND'
    },
    {
        'nom': 'Maison proche océan (quartier moyen)',
        'longitude': -121.96,
        'latitude': 37.58,
        'housing_median_age': 25,
        'total_rooms': 1500,
        'total_bedrooms': 350,
        'population': 950,
        'households': 320,
        'median_income': 4.2,
        'ocean_proximity': 'NEAR OCEAN'
    }
]

for i, exemple in enumerate(exemples, 1):
    print(f"\nExemple {i}: {exemple['nom']}")
    print("-" * 40)
    
    prix_predit = predire_prix(
        exemple['longitude'],
        exemple['latitude'],
        exemple['housing_median_age'],
        exemple['total_rooms'],
        exemple['total_bedrooms'],
        exemple['population'],
        exemple['households'],
        exemple['median_income'],
        exemple['ocean_proximity']
    )
    
    print(f"  Caractéristiques:")
    print(f"    - Localisation: ({exemple['longitude']}, {exemple['latitude']})")
    print(f"    - Âge: {exemple['housing_median_age']} ans")
    print(f"    - Pièces: {exemple['total_rooms']}")
    print(f"    - Chambres: {exemple['total_bedrooms']}")
    print(f"    - Population: {exemple['population']}")
    print(f"    - Ménages: {exemple['households']}")
    print(f"    - Revenu médian: ${exemple['median_income'] * 10000:,.0f}")
    print(f"    - Proximité océan: {exemple['ocean_proximity']}")
    print(f"\n  ➜ Prix prédit: ${prix_predit:,.2f}")

# 4. Mode interactif
print("\n" + "="*70)
print("MODE INTERACTIF - Prédire le prix d'une nouvelle propriété")
print("="*70)
print("\nRépondez aux questions suivantes pour obtenir une estimation du prix.")
print("(Appuyez sur Entrée pour utiliser des valeurs par défaut)\n")

def obtenir_input(message, valeur_defaut, type_conversion=float):
    """Fonction helper pour obtenir et valider les inputs utilisateur"""
    while True:
        try:
            valeur = input(f"{message} [{valeur_defaut}]: ").strip()
            if valeur == "":
                return type_conversion(valeur_defaut)
            return type_conversion(valeur)
        except ValueError:
            print(f"❌ Valeur invalide. Veuillez entrer un {type_conversion.__name__}.")

try:
    # Collecte des informations
    longitude = obtenir_input("Longitude", -122.23, float)
    latitude = obtenir_input("Latitude", 37.88, float)
    housing_median_age = obtenir_input("Âge médian du logement (années)", 30, int)
    total_rooms = obtenir_input("Nombre total de pièces", 1500, int)
    total_bedrooms = obtenir_input("Nombre total de chambres", 300, int)
    population = obtenir_input("Population du quartier", 800, int)
    households = obtenir_input("Nombre de ménages", 280, int)
    median_income = obtenir_input("Revenu médian (dizaines de milliers, ex: 5.0 = $50,000)", 4.0, float)
    
    print("\nOptions pour 'ocean_proximity':")
    print("  1. NEAR BAY")
    print("  2. <1H OCEAN")
    print("  3. INLAND")
    print("  4. NEAR OCEAN")
    print("  5. ISLAND")
    
    ocean_options = ['NEAR BAY', '<1H OCEAN', 'INLAND', 'NEAR OCEAN', 'ISLAND']
    ocean_choice = obtenir_input("Choisissez une option (1-5)", 1, int)
    ocean_proximity = ocean_options[ocean_choice - 1] if 1 <= ocean_choice <= 5 else 'INLAND'
    
    # Faire la prédiction
    print("\n" + "="*70)
    print("CALCUL DE LA PRÉDICTION...")
    print("="*70)
    
    prix_predit = predire_prix(
        longitude, latitude, housing_median_age, total_rooms,
        total_bedrooms, population, households, median_income,
        ocean_proximity
    )
    
    print("\n" + "🏠 " + "="*66 + " 🏠")
    print(f"  PRIX ESTIMÉ DE LA PROPRIÉTÉ: ${prix_predit:,.2f}")
    print("🏠 " + "="*66 + " 🏠")
    
    # Calculer quelques métriques dérivées
    rooms_per_household = total_rooms / households
    bedrooms_per_room = total_bedrooms / total_rooms
    population_per_household = population / households
    
    print("\n📊 MÉTRIQUES CALCULÉES:")
    print(f"  - Pièces par ménage: {rooms_per_household:.2f}")
    print(f"  - Ratio chambres/pièces: {bedrooms_per_room:.2f}")
    print(f"  - Population par ménage: {population_per_household:.2f}")
    
    # Estimation de la fourchette
    # En utilisant l'erreur moyenne du modèle (RMSE ~50k)
    print("\n📈 FOURCHETTE DE PRIX (estimation):")
    marge_erreur = 50000  # Approximation basée sur le RMSE typique
    print(f"  - Prix minimum estimé: ${max(0, prix_predit - marge_erreur):,.2f}")
    print(f"  - Prix maximum estimé: ${prix_predit + marge_erreur:,.2f}")
    
except KeyboardInterrupt:
    print("\n\n❌ Prédiction annulée par l'utilisateur.")
except Exception as e:
    print(f"\n❌ Erreur lors de la prédiction: {e}")

print("\n" + "="*70)
print("MERCI D'AVOIR UTILISÉ LE SYSTÈME DE PRÉDICTION!")
print("="*70)
