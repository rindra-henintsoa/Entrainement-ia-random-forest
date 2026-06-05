"""
Script de vérification de l'installation
Vérifie que tous les packages et fichiers sont présents
"""

import sys
import os

print("="*70)
print("VÉRIFICATION DE L'INSTALLATION")
print("="*70)

# 1. Vérifier la version de Python
print("\n1. VERSION DE PYTHON")
print("-"*70)
print(f"Version: {sys.version}")
python_version = sys.version_info
if python_version.major >= 3 and python_version.minor >= 8:
    print("✓ Version de Python compatible (>= 3.8)")
else:
    print("❌ Version de Python trop ancienne. Installez Python 3.8 ou plus récent")

# 2. Vérifier les packages
print("\n2. PACKAGES PYTHON")
print("-"*70)

packages_requis = {
    'pandas': 'pandas',
    'numpy': 'numpy',
    'sklearn': 'scikit-learn',
    'matplotlib': 'matplotlib',
    'seaborn': 'seaborn'
}

packages_ok = 0
packages_manquants = []

for module, nom_package in packages_requis.items():
    try:
        if module == 'sklearn':
            import sklearn
            version = sklearn.__version__
        else:
            mod = __import__(module)
            version = mod.__version__
        print(f"✓ {nom_package} (version {version})")
        packages_ok += 1
    except ImportError:
        print(f"❌ {nom_package} - NON INSTALLÉ")
        packages_manquants.append(nom_package)

print(f"\nRésumé: {packages_ok}/{len(packages_requis)} packages installés")

if packages_manquants:
    print("\n⚠️ Pour installer les packages manquants:")
    print(f"   pip install {' '.join(packages_manquants)}")

# 3. Vérifier les fichiers du projet
print("\n3. FICHIERS DU PROJET")
print("-"*70)

fichiers_requis = {
    'Dataset': ['1553768847-housing.csv'],
    'Scripts': [
        '1_exploration_donnees.py',
        '2_preparation_donnees.py',
        '3_entrainement_modeles.py',
        '4_optimisation_modele.py',
        '5_prediction_interactive.py',
        '6_generer_rapport.py',
        'run_all.py'
    ],
    'Documentation': [
        'README.md',
        'GUIDE_DEMARRAGE.md',
        'NOTES_PEDAGOGIQUES.md',
        'requirements.txt',
        'config.py'
    ]
}

fichiers_ok = 0
fichiers_total = sum(len(files) for files in fichiers_requis.values())

for categorie, fichiers in fichiers_requis.items():
    print(f"\n{categorie}:")
    for fichier in fichiers:
        if os.path.exists(fichier):
            taille = os.path.getsize(fichier)
            if taille > 1024*1024:
                taille_str = f"{taille/(1024*1024):.1f} MB"
            elif taille > 1024:
                taille_str = f"{taille/1024:.1f} KB"
            else:
                taille_str = f"{taille} B"
            print(f"  ✓ {fichier:<35} ({taille_str})")
            fichiers_ok += 1
        else:
            print(f"  ❌ {fichier} - MANQUANT")

print(f"\nRésumé: {fichiers_ok}/{fichiers_total} fichiers présents")

# 4. Vérifier l'environnement virtuel
print("\n4. ENVIRONNEMENT VIRTUEL")
print("-"*70)

if hasattr(sys, 'base_prefix'):
    if sys.prefix != sys.base_prefix:
        print(f"✓ Environnement virtuel activé")
        print(f"  Emplacement: {sys.prefix}")
    else:
        print("⚠️ Environnement virtuel non activé")
        print("  Recommandation: Activez sklearn-env")
        if os.name == 'nt':  # Windows
            print("  Commande: sklearn-env\\Scripts\\activate")
        else:  # Unix/MacOS
            print("  Commande: source sklearn-env/bin/activate")

# 5. Tester l'import des principales fonctions
print("\n5. TEST DES IMPORTS")
print("-"*70)

tests_imports = [
    ("pandas.read_csv", "Lecture CSV"),
    ("numpy.array", "Arrays NumPy"),
    ("sklearn.model_selection.train_test_split", "Division train/test"),
    ("sklearn.ensemble.RandomForestRegressor", "Random Forest"),
    ("matplotlib.pyplot.figure", "Graphiques Matplotlib"),
    ("seaborn.heatmap", "Graphiques Seaborn")
]

imports_ok = 0
for import_path, description in tests_imports:
    try:
        parts = import_path.split('.')
        module_name = parts[0]
        mod = __import__(module_name)
        
        # Naviguer dans les sous-modules
        for part in parts[1:]:
            mod = getattr(mod, part)
        
        print(f"✓ {description}")
        imports_ok += 1
    except Exception as e:
        print(f"❌ {description} - {str(e)}")

print(f"\nRésumé: {imports_ok}/{len(tests_imports)} imports réussis")

# 6. Résumé final
print("\n" + "="*70)
print("RÉSUMÉ")
print("="*70)

tout_ok = (
    packages_ok == len(packages_requis) and
    fichiers_ok == fichiers_total and
    imports_ok == len(tests_imports)
)

if tout_ok:
    print("\n✅ INSTALLATION COMPLÈTE ET FONCTIONNELLE!")
    print("\nVous pouvez maintenant:")
    print("  1. Exécuter: python run_all.py")
    print("  2. Ou exécuter les scripts individuellement")
    print("  3. Consulter GUIDE_DEMARRAGE.md pour commencer")
else:
    print("\n⚠️ INSTALLATION INCOMPLÈTE")
    print("\nProblèmes détectés:")
    
    if packages_ok < len(packages_requis):
        print(f"  - {len(packages_requis) - packages_ok} package(s) manquant(s)")
    
    if fichiers_ok < fichiers_total:
        print(f"  - {fichiers_total - fichiers_ok} fichier(s) manquant(s)")
    
    if imports_ok < len(tests_imports):
        print(f"  - {len(tests_imports) - imports_ok} import(s) échoué(s)")
    
    print("\nSolutions:")
    if packages_manquants:
        print(f"  1. Installer les packages: pip install {' '.join(packages_manquants)}")
    print("  2. Vérifier que vous êtes dans le bon répertoire")
    print("  3. Consulter README.md pour plus d'aide")

print("\n" + "="*70)

# 7. Test rapide de chargement du dataset
print("\n6. TEST DE CHARGEMENT DU DATASET")
print("-"*70)

try:
    import pandas as pd
    df = pd.read_csv('1553768847-housing.csv')
    print(f"✓ Dataset chargé avec succès")
    print(f"  - {len(df)} lignes")
    print(f"  - {len(df.columns)} colonnes")
    print(f"  - Colonnes: {', '.join(df.columns.tolist())}")
except Exception as e:
    print(f"❌ Erreur lors du chargement: {e}")

print("\n" + "="*70)
print("Vérification terminée!")
print("="*70)
