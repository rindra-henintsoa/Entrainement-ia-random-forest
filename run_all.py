"""
Script principal pour exécuter l'ensemble du pipeline
"""

import os
import sys
import subprocess
import time

print("="*70)
print("PIPELINE COMPLET D'ENTRAÎNEMENT IA - PRÉDICTION DES PRIX IMMOBILIERS")
print("="*70)

scripts = [
    ("1_exploration_donnees.py", "Exploration des données"),
    ("2_preparation_donnees.py", "Préparation des données"),
    ("3_entrainement_modeles.py", "Entraînement des modèles"),
    ("4_optimisation_modele.py", "Optimisation du modèle (peut prendre 10-30 min)"),
    ("5_prediction_interactive.py", "Prédictions interactives")
]

def executer_script(nom_script, description):
    """Exécute un script Python et gère les erreurs"""
    print(f"\n{'='*70}")
    print(f"ÉTAPE: {description}")
    print(f"Script: {nom_script}")
    print(f"{'='*70}\n")
    
    try:
        start_time = time.time()
        result = subprocess.run(
            [sys.executable, nom_script],
            check=True,
            capture_output=False,
            text=True
        )
        elapsed_time = time.time() - start_time
        print(f"\n✓ {nom_script} exécuté avec succès en {elapsed_time:.2f}s")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Erreur lors de l'exécution de {nom_script}")
        print(f"Code de retour: {e.returncode}")
        return False
    except FileNotFoundError:
        print(f"\n❌ Fichier non trouvé: {nom_script}")
        return False

def afficher_menu():
    """Affiche le menu interactif"""
    print("\n" + "="*70)
    print("MENU PRINCIPAL")
    print("="*70)
    print("\nOptions:")
    print("  1. Exécuter tout le pipeline (étapes 1-4)")
    print("  2. Exécuter seulement l'exploration (étape 1)")
    print("  3. Exécuter préparation + entraînement (étapes 2-3)")
    print("  4. Exécuter optimisation uniquement (étape 4)")
    print("  5. Lancer mode prédiction interactive (étape 5)")
    print("  6. Exécuter étape par étape (avec pauses)")
    print("  0. Quitter")
    print("\n" + "="*70)

def main():
    """Fonction principale"""
    while True:
        afficher_menu()
        
        try:
            choix = input("\nVotre choix (0-6): ").strip()
            
            if choix == '0':
                print("\n✓ Au revoir!")
                break
                
            elif choix == '1':
                print("\n🚀 Exécution complète du pipeline (étapes 1-4)...")
                start_total = time.time()
                
                for i in range(4):
                    success = executer_script(scripts[i][0], scripts[i][1])
                    if not success:
                        print(f"\n❌ Arrêt du pipeline à cause d'une erreur")
                        break
                else:
                    total_time = time.time() - start_total
                    print("\n" + "="*70)
                    print("✓ PIPELINE COMPLET TERMINÉ AVEC SUCCÈS!")
                    print(f"Temps total: {total_time/60:.2f} minutes")
                    print("="*70)
                    
            elif choix == '2':
                executer_script(scripts[0][0], scripts[0][1])
                
            elif choix == '3':
                print("\n🚀 Exécution de la préparation et de l'entraînement...")
                if executer_script(scripts[1][0], scripts[1][1]):
                    executer_script(scripts[2][0], scripts[2][1])
                    
            elif choix == '4':
                executer_script(scripts[3][0], scripts[3][1])
                
            elif choix == '5':
                executer_script(scripts[4][0], scripts[4][1])
                
            elif choix == '6':
                print("\n🚀 Exécution étape par étape...")
                for i, (script, desc) in enumerate(scripts[:4], 1):
                    input(f"\nAppuyez sur Entrée pour exécuter l'étape {i}: {desc}")
                    success = executer_script(script, desc)
                    if not success:
                        print(f"\n❌ Arrêt à l'étape {i}")
                        break
                        
            else:
                print("❌ Choix invalide. Veuillez entrer un nombre entre 0 et 6.")
                
        except KeyboardInterrupt:
            print("\n\n❌ Interruption par l'utilisateur")
            break
        except Exception as e:
            print(f"\n❌ Erreur inattendue: {e}")

if __name__ == "__main__":
    # Vérifier que nous sommes dans le bon répertoire
    if not os.path.exists('1553768847-housing.csv'):
        print("❌ ERREUR: Le fichier de données '1553768847-housing.csv' est introuvable.")
        print("Assurez-vous d'exécuter ce script depuis le répertoire du projet.")
        sys.exit(1)
    
    main()
