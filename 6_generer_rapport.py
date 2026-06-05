"""
Script 6 (BONUS): Génération d'un rapport HTML interactif
Ce script crée un rapport visuel complet avec tous les résultats
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime

print("="*70)
print("GÉNÉRATION DU RAPPORT HTML")
print("="*70)

# Vérifier que les fichiers nécessaires existent
required_files = {
    'resultats_modeles.csv': 'Résultats des modèles',
    'exploration_donnees.png': 'Graphiques d\'exploration',
    'matrice_correlation.png': 'Matrice de corrélation',
    'comparaison_modeles.png': 'Comparaison des modèles',
}

print("\n1. VÉRIFICATION DES FICHIERS")
print("-"*70)
missing_files = []
for file, description in required_files.items():
    if os.path.exists(file):
        print(f"✓ {description} : {file}")
    else:
        print(f"❌ Manquant : {file}")
        missing_files.append(file)

if missing_files:
    print(f"\n⚠️ Attention : {len(missing_files)} fichier(s) manquant(s)")
    print("Exécutez d'abord les scripts 1 à 3 pour générer tous les fichiers")

# Charger les résultats si disponibles
print("\n2. CHARGEMENT DES RÉSULTATS")
print("-"*70)

results_df = None
if os.path.exists('resultats_modeles.csv'):
    results_df = pd.read_csv('resultats_modeles.csv')
    print(f"✓ Résultats chargés : {len(results_df)} modèles")
else:
    print("❌ Fichier resultats_modeles.csv non trouvé")

# Générer le rapport HTML
print("\n3. GÉNÉRATION DU RAPPORT HTML")
print("-"*70)

html_content = f"""
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Rapport d'Entraînement IA - Prédiction des Prix Immobiliers</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
        }}
        
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        
        .header p {{
            font-size: 1.2em;
            opacity: 0.9;
        }}
        
        .content {{
            padding: 40px;
        }}
        
        .section {{
            margin-bottom: 40px;
            border-bottom: 2px solid #eee;
            padding-bottom: 30px;
        }}
        
        .section:last-child {{
            border-bottom: none;
        }}
        
        h2 {{
            color: #667eea;
            margin-bottom: 20px;
            font-size: 2em;
            border-left: 4px solid #667eea;
            padding-left: 15px;
        }}
        
        h3 {{
            color: #764ba2;
            margin: 20px 0 10px 0;
            font-size: 1.5em;
        }}
        
        .info-box {{
            background: #f8f9fa;
            border-left: 4px solid #667eea;
            padding: 20px;
            margin: 20px 0;
            border-radius: 5px;
        }}
        
        .info-box strong {{
            color: #667eea;
        }}
        
        .image-container {{
            margin: 20px 0;
            text-align: center;
        }}
        
        .image-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            margin: 10px 0;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        
        th {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px;
            text-align: left;
            font-weight: 600;
        }}
        
        td {{
            padding: 12px 15px;
            border-bottom: 1px solid #eee;
        }}
        
        tr:hover {{
            background: #f8f9fa;
        }}
        
        tr:nth-child(even) {{
            background: #f8f9fa;
        }}
        
        .metric {{
            display: inline-block;
            background: #667eea;
            color: white;
            padding: 10px 20px;
            margin: 5px;
            border-radius: 5px;
            font-weight: 600;
        }}
        
        .best-model {{
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
            text-align: center;
        }}
        
        .best-model h3 {{
            color: white;
            margin-bottom: 10px;
        }}
        
        .footer {{
            background: #2d3748;
            color: white;
            text-align: center;
            padding: 20px;
        }}
        
        .warning {{
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 15px;
            margin: 15px 0;
            border-radius: 5px;
        }}
        
        .success {{
            background: #d4edda;
            border-left: 4px solid #28a745;
            padding: 15px;
            margin: 15px 0;
            border-radius: 5px;
        }}
        
        code {{
            background: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        
        .stat-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 25px;
            border-radius: 8px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        
        .stat-card h4 {{
            font-size: 1em;
            margin-bottom: 10px;
            opacity: 0.9;
        }}
        
        .stat-card .value {{
            font-size: 2em;
            font-weight: bold;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏠 Rapport d'Entraînement IA</h1>
            <p>Prédiction des Prix Immobiliers en Californie</p>
            <p style="font-size: 0.9em; margin-top: 10px;">Généré le {datetime.now().strftime('%d/%m/%Y à %H:%M')}</p>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>📊 Résumé du Projet</h2>
                <div class="info-box">
                    <p><strong>Objectif :</strong> Prédire le prix médian des maisons en Californie en utilisant des algorithmes de Machine Learning</p>
                    <p><strong>Dataset :</strong> 20,640 propriétés avec 10 caractéristiques</p>
                    <p><strong>Type de problème :</strong> Régression supervisée</p>
                    <p><strong>Bibliothèques :</strong> scikit-learn, pandas, numpy, matplotlib, seaborn</p>
                </div>
                
                <div class="stats-grid">
                    <div class="stat-card">
                        <h4>📈 Nombre d'exemples</h4>
                        <div class="value">20,640</div>
                    </div>
                    <div class="stat-card">
                        <h4>🔢 Nombre de features</h4>
                        <div class="value">10</div>
                    </div>
                    <div class="stat-card">
                        <h4>🤖 Modèles testés</h4>
                        <div class="value">{len(results_df) if results_df is not None else 'N/A'}</div>
                    </div>
                    <div class="stat-card">
                        <h4>📂 Division</h4>
                        <div class="value">80/20</div>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>🔍 Exploration des Données</h2>
                <div class="info-box">
                    <h3>Caractéristiques du Dataset</h3>
                    <ul style="margin-left: 20px; margin-top: 10px;">
                        <li><strong>longitude</strong> : Longitude de la propriété</li>
                        <li><strong>latitude</strong> : Latitude de la propriété</li>
                        <li><strong>housing_median_age</strong> : Âge médian du logement</li>
                        <li><strong>total_rooms</strong> : Nombre total de pièces</li>
                        <li><strong>total_bedrooms</strong> : Nombre total de chambres</li>
                        <li><strong>population</strong> : Population du quartier</li>
                        <li><strong>households</strong> : Nombre de ménages</li>
                        <li><strong>median_income</strong> : Revenu médian (en dizaines de milliers)</li>
                        <li><strong>ocean_proximity</strong> : Proximité de l'océan (catégoriel)</li>
                        <li><strong>median_house_value</strong> : Valeur médiane des maisons (cible)</li>
                    </ul>
                </div>
                
                {'<div class="image-container"><img src="exploration_donnees.png" alt="Exploration des données"><p><em>Visualisations de la distribution des données</em></p></div>' if os.path.exists('exploration_donnees.png') else '<div class="warning">⚠️ Graphique d\'exploration non disponible</div>'}
                
                {'<div class="image-container"><img src="matrice_correlation.png" alt="Matrice de corrélation"><p><em>Matrice de corrélation entre les variables</em></p></div>' if os.path.exists('matrice_correlation.png') else '<div class="warning">⚠️ Matrice de corrélation non disponible</div>'}
                
                <div class="success">
                    <strong>✓ Observations clés :</strong>
                    <ul style="margin-left: 20px; margin-top: 10px;">
                        <li>Le <strong>revenu médian</strong> est la variable la plus corrélée avec le prix (0.688)</li>
                        <li>207 valeurs manquantes dans <code>total_bedrooms</code> (1%)</li>
                        <li>Distribution géographique concentrée sur la côte</li>
                        <li>Forte variance des prix (14,999$ à 500,001$)</li>
                    </ul>
                </div>
            </div>
            
            <div class="section">
                <h2>🔧 Préparation des Données</h2>
                <div class="info-box">
                    <h3>Étapes de prétraitement</h3>
                    <ol style="margin-left: 20px; margin-top: 10px;">
                        <li><strong>Feature Engineering</strong> : Création de 3 nouvelles features
                            <ul style="margin-left: 20px;">
                                <li>rooms_per_household</li>
                                <li>bedrooms_per_room</li>
                                <li>population_per_household</li>
                            </ul>
                        </li>
                        <li><strong>Imputation</strong> : Remplissage des valeurs manquantes par la médiane</li>
                        <li><strong>Standardisation</strong> : Normalisation des features numériques (mean=0, std=1)</li>
                        <li><strong>Encodage</strong> : One-Hot Encoding pour ocean_proximity</li>
                        <li><strong>Division</strong> : 80% train (16,512 ex.) / 20% test (4,128 ex.)</li>
                    </ol>
                </div>
            </div>
"""

# Ajouter les résultats des modèles si disponibles
if results_df is not None:
    # Trouver le meilleur modèle
    best_model_row = results_df.iloc[results_df['Test RMSE'].idxmin()]
    
    html_content += f"""
            <div class="section">
                <h2>🤖 Résultats des Modèles</h2>
                
                <div class="best-model">
                    <h3>🏆 Meilleur Modèle : {best_model_row['Modèle']}</h3>
                    <div style="margin-top: 15px;">
                        <span class="metric">RMSE: ${best_model_row['Test RMSE']:,.2f}</span>
                        <span class="metric">R²: {best_model_row['Test R²']:.4f}</span>
                        <span class="metric">Temps: {best_model_row['Temps (s)']:.2f}s</span>
                    </div>
                </div>
                
                <h3>Comparaison de tous les modèles</h3>
                <table>
                    <thead>
                        <tr>
                            <th>Modèle</th>
                            <th>Train RMSE</th>
                            <th>Test RMSE</th>
                            <th>Test R²</th>
                            <th>Temps (s)</th>
                        </tr>
                    </thead>
                    <tbody>
    """
    
    for _, row in results_df.iterrows():
        html_content += f"""
                        <tr>
                            <td><strong>{row['Modèle']}</strong></td>
                            <td>${row['Train RMSE']:,.2f}</td>
                            <td>${row['Test RMSE']:,.2f}</td>
                            <td>{row['Test R²']:.4f}</td>
                            <td>{row['Temps (s)']:.2f}s</td>
                        </tr>
        """
    
    html_content += """
                    </tbody>
                </table>
    """
    
    if os.path.exists('comparaison_modeles.png'):
        html_content += """
                <div class="image-container">
                    <img src="comparaison_modeles.png" alt="Comparaison des modèles">
                    <p><em>Visualisation comparative des performances</em></p>
                </div>
        """

html_content += """
            </div>
            
            <div class="section">
                <h2>📈 Interprétation des Résultats</h2>
                <div class="info-box">
                    <h3>Métriques expliquées</h3>
                    <ul style="margin-left: 20px; margin-top: 10px;">
                        <li><strong>RMSE (Root Mean Squared Error)</strong> : Erreur moyenne en dollars. Plus c'est bas, mieux c'est.</li>
                        <li><strong>MAE (Mean Absolute Error)</strong> : Erreur absolue moyenne. Plus simple à interpréter que RMSE.</li>
                        <li><strong>R² Score</strong> : Coefficient de détermination (0 à 1). Indique le % de variance expliquée par le modèle.</li>
                    </ul>
                </div>
                
                <div class="warning">
                    <strong>⚠️ Attention à l'overfitting</strong>
                    <p style="margin-top: 10px;">Si le RMSE Train est beaucoup plus bas que le RMSE Test, le modèle est probablement en surapprentissage.</p>
                </div>
            </div>
            
            <div class="section">
                <h2>🎯 Prochaines Étapes</h2>
                <div class="info-box">
                    <h3>Améliorations possibles</h3>
                    <ol style="margin-left: 20px; margin-top: 10px;">
                        <li>Optimiser les hyperparamètres avec GridSearchCV (script 4)</li>
                        <li>Tester d'autres algorithmes (XGBoost, LightGBM, CatBoost)</li>
                        <li>Créer plus de features (feature engineering avancé)</li>
                        <li>Gérer les outliers et valeurs extrêmes</li>
                        <li>Utiliser des techniques d'ensemble (stacking, blending)</li>
                        <li>Déployer le modèle en production (API REST)</li>
                    </ol>
                </div>
            </div>
            
            <div class="section">
                <h2>💻 Comment Utiliser ce Projet</h2>
                <div class="info-box">
                    <h3>Scripts disponibles</h3>
                    <ul style="margin-left: 20px; margin-top: 10px;">
                        <li><code>1_exploration_donnees.py</code> - Exploration et visualisation</li>
                        <li><code>2_preparation_donnees.py</code> - Prétraitement des données</li>
                        <li><code>3_entrainement_modeles.py</code> - Entraînement et comparaison</li>
                        <li><code>4_optimisation_modele.py</code> - Optimisation avec GridSearch</li>
                        <li><code>5_prediction_interactive.py</code> - Système de prédiction</li>
                        <li><code>run_all.py</code> - Exécution complète du pipeline</li>
                    </ul>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p>🎓 Projet éducatif de Machine Learning avec scikit-learn</p>
            <p style="margin-top: 10px; opacity: 0.8;">Généré automatiquement par 6_generer_rapport.py</p>
        </div>
    </div>
</body>
</html>
"""

# Sauvegarder le fichier HTML
output_file = 'rapport_ia.html'
with open(output_file, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"✓ Rapport HTML généré : {output_file}")

# Ouvrir automatiquement le rapport dans le navigateur
print("\n4. OUVERTURE DU RAPPORT")
print("-"*70)
try:
    import webbrowser
    webbrowser.open('file://' + os.path.abspath(output_file))
    print("✓ Rapport ouvert dans votre navigateur")
except Exception as e:
    print(f"⚠️ Impossible d'ouvrir automatiquement le navigateur: {e}")
    print(f"Ouvrez manuellement le fichier : {os.path.abspath(output_file)}")

print("\n" + "="*70)
print("RAPPORT GÉNÉRÉ AVEC SUCCÈS!")
print("="*70)
print(f"\nFichier : {output_file}")
print(f"Emplacement : {os.path.abspath(output_file)}")
