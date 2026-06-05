"""
VIEWS/ROUTES - Définition des routes de l'application
"""

from flask import render_template
from app.controllers.main_controller import MainController

# Instance globale du contrôleur
controller = MainController()

def register_routes(app):
    """Enregistre toutes les routes de l'application"""
    
    # =====================================================================
    # ROUTES POUR LES PAGES HTML
    # =====================================================================
    
    @app.route('/')
    def index():
        """Page d'accueil"""
        return render_template('index.html')
    
    @app.route('/dashboard')
    def dashboard():
        """Tableau de bord"""
        return render_template('dashboard.html')
    
    @app.route('/training')
    def training():
        """Page d'entraînement"""
        return render_template('training.html')
    
    @app.route('/prediction')
    def prediction():
        """Page de prédiction"""
        return render_template('prediction.html')
    
    @app.route('/education')
    def education():
        """Page éducative"""
        return render_template('education.html')
    
    # =====================================================================
    # API ENDPOINTS - DONNÉES
    # =====================================================================
    
    @app.route('/api/status', methods=['GET'])
    def api_status():
        """Retourne le statut de l'application"""
        return controller.get_status()
    
    @app.route('/api/load-data', methods=['POST'])
    def api_load_data():
        """Charge les données"""
        return controller.load_data()
    
    @app.route('/api/data-info', methods=['GET'])
    def api_data_info():
        """Retourne les informations sur les données"""
        return controller.get_data_info()
    
    @app.route('/api/prepare-data', methods=['POST'])
    def api_prepare_data():
        """Prépare les données"""
        return controller.prepare_data()
    
    @app.route('/api/correlation', methods=['GET'])
    def api_correlation():
        """Retourne la matrice de corrélation"""
        return controller.get_correlation_matrix()
    
    @app.route('/api/ocean-distribution', methods=['GET'])
    def api_ocean_distribution():
        """Retourne la distribution ocean_proximity"""
        return controller.get_ocean_distribution()
    
    # =====================================================================
    # API ENDPOINTS - MODÈLE
    # =====================================================================
    
    @app.route('/api/create-model', methods=['POST'])
    def api_create_model():
        """Crée le modèle Random Forest"""
        return controller.create_model()
    
    @app.route('/api/train-model', methods=['POST'])
    def api_train_model():
        """Entraîne le modèle"""
        return controller.train_model()
    
    @app.route('/api/model-info', methods=['GET'])
    def api_model_info():
        """Retourne les informations du modèle"""
        return controller.get_model_info()
    
    @app.route('/api/feature-importance', methods=['POST'])
    def api_feature_importance():
        """Retourne l'importance des features"""
        return controller.get_feature_importance()
    
    @app.route('/api/cross-validate', methods=['POST'])
    def api_cross_validate():
        """Effectue une validation croisée"""
        return controller.cross_validate_model()
    
    @app.route('/api/optimize', methods=['POST'])
    def api_optimize():
        """Optimise les hyperparamètres"""
        return controller.optimize_model()
    
    @app.route('/api/predict', methods=['POST'])
    def api_predict():
        """Fait une prédiction"""
        return controller.predict()
    
    @app.route('/api/training-history', methods=['GET'])
    def api_training_history():
        """Retourne l'historique d'entraînement"""
        return controller.get_training_history()
    
    @app.route('/api/rf-explanation', methods=['GET'])
    def api_rf_explanation():
        """Retourne une explication du Random Forest"""
        return controller.get_rf_explanation()
