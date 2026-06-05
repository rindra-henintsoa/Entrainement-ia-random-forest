"""
Point d'entrée de l'application Flask MVC
Application web éducative pour comprendre Random Forest
"""

from app import create_app
import sys
import os

# Ajouter le répertoire racine au path pour l'import du dataset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = create_app()

if __name__ == '__main__':
    print("="*70)
    print("🚀 LANCEMENT DE L'APPLICATION WEB - RANDOM FOREST ÉDUCATIF")
    print("="*70)
    print("\n📊 Application de Machine Learning avec Architecture MVC")
    print("\n🌐 Accès:")
    print("   - Interface web: http://localhost:5000")
    print("   - Dashboard: http://localhost:5000/dashboard")
    print("   - Entraînement: http://localhost:5000/training")
    print("   - Prédiction: http://localhost:5000/prediction")
    print("   - Éducation: http://localhost:5000/education")
    print("\n💡 Appuyez sur Ctrl+C pour arrêter le serveur")
    print("="*70)
    print()
    
    app.run(debug=True, host='0.0.0.0', port=5000)
