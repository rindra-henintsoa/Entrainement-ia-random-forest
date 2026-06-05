"""
Script 1: Exploration des données du dataset Housing
Ce script permet de découvrir et comprendre la structure des données
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration pour l'affichage
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
sns.set_style('whitegrid')

print("="*70)
print("EXPLORATION DU DATASET HOUSING")
print("="*70)

# 1. Chargement des données
print("\n1. CHARGEMENT DES DONNÉES")
print("-"*70)
df = pd.read_csv('1553768847-housing.csv')
print(f"✓ Dataset chargé avec succès: {df.shape[0]} lignes, {df.shape[1]} colonnes")

# 2. Aperçu des premières lignes
print("\n2. APERÇU DES PREMIÈRES LIGNES")
print("-"*70)
print(df.head(10))

# 3. Informations sur les colonnes
print("\n3. INFORMATIONS SUR LES COLONNES")
print("-"*70)
print(df.info())

# 4. Statistiques descriptives
print("\n4. STATISTIQUES DESCRIPTIVES")
print("-"*70)
print(df.describe())

# 5. Valeurs manquantes
print("\n5. ANALYSE DES VALEURS MANQUANTES")
print("-"*70)
valeurs_manquantes = df.isnull().sum()
pourcentage_manquant = (valeurs_manquantes / len(df)) * 100
resume_manquant = pd.DataFrame({
    'Colonne': valeurs_manquantes.index,
    'Valeurs Manquantes': valeurs_manquantes.values,
    'Pourcentage (%)': pourcentage_manquant.values
})
print(resume_manquant[resume_manquant['Valeurs Manquantes'] > 0])

# 6. Distribution de la variable cible
print("\n6. DISTRIBUTION DE LA VARIABLE CIBLE (median_house_value)")
print("-"*70)
print(f"Minimum: ${df['median_house_value'].min():,.2f}")
print(f"Maximum: ${df['median_house_value'].max():,.2f}")
print(f"Moyenne: ${df['median_house_value'].mean():,.2f}")
print(f"Médiane: ${df['median_house_value'].median():,.2f}")

# 7. Distribution de la variable catégorielle
print("\n7. DISTRIBUTION DE 'ocean_proximity'")
print("-"*70)
print(df['ocean_proximity'].value_counts())

# 8. Création de visualisations
print("\n8. CRÉATION DES VISUALISATIONS")
print("-"*70)

# Figure 1: Distribution de la variable cible
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.hist(df['median_house_value'], bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('Valeur médiane des maisons ($)')
plt.ylabel('Fréquence')
plt.title('Distribution des valeurs de maisons')
plt.grid(True, alpha=0.3)

# Figure 2: Carte géographique des prix
plt.subplot(2, 3, 2)
scatter = plt.scatter(df['longitude'], df['latitude'], 
                     c=df['median_house_value'], 
                     cmap='viridis', 
                     alpha=0.4, 
                     s=10)
plt.colorbar(scatter, label='Prix médian ($)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Localisation géographique des propriétés')
plt.grid(True, alpha=0.3)

# Figure 3: Distribution par proximité de l'océan
plt.subplot(2, 3, 3)
ocean_counts = df['ocean_proximity'].value_counts()
plt.bar(range(len(ocean_counts)), ocean_counts.values)
plt.xticks(range(len(ocean_counts)), ocean_counts.index, rotation=45, ha='right')
plt.xlabel('Proximité océan')
plt.ylabel('Nombre de propriétés')
plt.title('Distribution par proximité océan')
plt.grid(True, alpha=0.3)

# Figure 4: Revenu médian vs Prix
plt.subplot(2, 3, 4)
plt.scatter(df['median_income'], df['median_house_value'], alpha=0.3, s=10)
plt.xlabel('Revenu médian')
plt.ylabel('Valeur médiane des maisons ($)')
plt.title('Relation Revenu vs Prix')
plt.grid(True, alpha=0.3)

# Figure 5: Âge des logements
plt.subplot(2, 3, 5)
plt.hist(df['housing_median_age'], bins=30, edgecolor='black', alpha=0.7, color='coral')
plt.xlabel('Âge médian du logement')
plt.ylabel('Fréquence')
plt.title('Distribution de l\'âge des logements')
plt.grid(True, alpha=0.3)

# Figure 6: Boxplot des prix par proximité océan
plt.subplot(2, 3, 6)
df_sorted = df.sort_values('median_house_value')
ocean_order = df.groupby('ocean_proximity')['median_house_value'].median().sort_values().index
positions = []
labels = []
for i, ocean in enumerate(ocean_order):
    data = df[df['ocean_proximity'] == ocean]['median_house_value']
    positions.append(i)
    labels.append(ocean)
    plt.boxplot([data], positions=[i], widths=0.6)
plt.xticks(positions, labels, rotation=45, ha='right')
plt.ylabel('Valeur médiane des maisons ($)')
plt.title('Prix par proximité océan')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('exploration_donnees.png', dpi=300, bbox_inches='tight')
print("✓ Graphiques sauvegardés dans 'exploration_donnees.png'")

# 9. Matrice de corrélation
print("\n9. MATRICE DE CORRÉLATION")
print("-"*70)
plt.figure(figsize=(12, 10))
correlation_matrix = df.select_dtypes(include=[np.number]).corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Matrice de corrélation des variables numériques', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('matrice_correlation.png', dpi=300, bbox_inches='tight')
print("✓ Matrice de corrélation sauvegardée dans 'matrice_correlation.png'")

# 10. Corrélations avec la variable cible
print("\n10. CORRÉLATIONS AVEC LA VARIABLE CIBLE")
print("-"*70)
correlations = correlation_matrix['median_house_value'].sort_values(ascending=False)
print(correlations)

print("\n" + "="*70)
print("EXPLORATION TERMINÉE AVEC SUCCÈS!")
print("="*70)
print("\nFichiers générés:")
print("  - exploration_donnees.png")
print("  - matrice_correlation.png")
