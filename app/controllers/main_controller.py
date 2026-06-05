"""
CONTROLLER - Contrôleur principal
Gère la logique métier et coordonne les modèles et les vues
"""

from flask import jsonify, request
from app.models.data_model import DataModel
from app.models.ml_model import MLModel
import numpy as np

class MainController:
    """Contrôleur principal de l'application"""
    
    def __init__(self):
        self.data_model = DataModel()
        self.ml_model = MLModel()
        self.is_data_loaded = False
        self.is_data_prepared = False
        self.is_model_trained = False
        
    def load_data(self):
        """Charge les données"""
        result = self.data_model.load_data()
        if result['success']:
            self.is_data_loaded = True
        return jsonify(result)
    
    def get_data_info(self):
        """Retourne les informations sur les données"""
        if not self.is_data_loaded:
            return jsonify({'success': False, 'error': 'Données non chargées'})
        
        info = self.data_model.get_data_info()
        return jsonify({'success': True, 'data': info})
    
    def prepare_data(self):
        """Prépare les données"""
        if not self.is_data_loaded:
            return jsonify({'success': False, 'error': 'Charger les données d\'abord'})
        
        data = request.get_json() if request.is_json else {}
        test_size = data.get('test_size', 0.2)
        random_state = data.get('random_state', 42)
        
        result = self.data_model.prepare_data(test_size, random_state)
        if result['success']:
            self.is_data_prepared = True
        
        return jsonify(result)
    
    def create_model(self):
        """Crée le modèle Random Forest"""
        if not self.is_data_prepared:
            return jsonify({'success': False, 'error': 'Préparer les données d\'abord'})
        
        data = request.get_json() if request.is_json else {}
        
        params = {
            'n_estimators': data.get('n_estimators', 100),
            'max_depth': data.get('max_depth', 10),
            'min_samples_split': data.get('min_samples_split', 2),
            'min_samples_leaf': data.get('min_samples_leaf', 1),
            'max_features': data.get('max_features', 'sqrt'),
            'random_state': data.get('random_state', 42)
        }
        
        result = self.ml_model.create_model(**params)
        return jsonify(result)
    
    def train_model(self):
        """Entraîne le modèle"""
        if not self.is_data_prepared:
            return jsonify({'success': False, 'error': 'Préparer les données d\'abord'})
        
        if self.ml_model.model is None:
            return jsonify({'success': False, 'error': 'Créer le modèle d\'abord'})
        
        # Récupérer les données préparées
        data = self.data_model.get_train_test_data()
        
        result = self.ml_model.train(
            data['X_train'], data['y_train'],
            data['X_test'], data['y_test']
        )
        
        if result['success']:
            self.is_model_trained = True
        
        return jsonify(result)
    
    def get_feature_importance(self):
        """Retourne l'importance des features"""
        if not self.is_model_trained:
            return jsonify({'success': False, 'error': 'Entraîner le modèle d\'abord'})
        
        data = request.get_json() if request.is_json else {}
        top_n = data.get('top_n', 10)
        
        importance = self.ml_model.get_feature_importance(
            self.data_model.feature_names, 
            top_n
        )
        
        return jsonify({'success': True, 'importance': importance})
    
    def cross_validate_model(self):
        """Effectue une validation croisée"""
        if self.ml_model.model is None:
            return jsonify({'success': False, 'error': 'Créer le modèle d\'abord'})
        
        if not self.is_data_prepared:
            return jsonify({'success': False, 'error': 'Préparer les données d\'abord'})
        
        data = request.get_json() if request.is_json else {}
        cv = data.get('cv', 5)
        
        train_data = self.data_model.get_train_test_data()
        result = self.ml_model.cross_validate(
            train_data['X_train'], 
            train_data['y_train'],
            cv
        )
        
        return jsonify(result)
    
    def optimize_model(self):
        """Optimise les hyperparamètres"""
        if not self.is_data_prepared:
            return jsonify({'success': False, 'error': 'Préparer les données d\'abord'})
        
        data = request.get_json() if request.is_json else {}
        
        param_grid = data.get('param_grid', {
            'n_estimators': [50, 100, 150],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        })
        
        cv = data.get('cv', 3)
        
        train_data = self.data_model.get_train_test_data()
        result = self.ml_model.optimize(
            train_data['X_train'],
            train_data['y_train'],
            param_grid,
            cv
        )
        
        if result['success']:
            self.is_model_trained = True
        
        return jsonify(result)
    
    def predict(self):
        """Fait une prédiction"""
        if not self.is_model_trained:
            return jsonify({'success': False, 'error': 'Entraîner le modèle d\'abord'})
        
        data = request.get_json()
        
        # Créer un DataFrame avec les données
        import pandas as pd
        input_data = pd.DataFrame({
            'longitude': [data['longitude']],
            'latitude': [data['latitude']],
            'housing_median_age': [data['housing_median_age']],
            'total_rooms': [data['total_rooms']],
            'total_bedrooms': [data['total_bedrooms']],
            'population': [data['population']],
            'households': [data['households']],
            'median_income': [data['median_income']],
            'ocean_proximity': [data['ocean_proximity']]
        })
        
        # Feature engineering
        input_data['rooms_per_household'] = input_data['total_rooms'] / input_data['households']
        input_data['bedrooms_per_room'] = input_data['total_bedrooms'] / input_data['total_rooms']
        input_data['population_per_household'] = input_data['population'] / input_data['households']
        input_data.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        # Prétraitement
        input_prepared = self.data_model.preprocessor.transform(input_data)
        
        # Prédiction
        prediction = self.ml_model.predict(input_prepared)
        
        if prediction is not None:
            return jsonify({
                'success': True,
                'prediction': prediction,
                'prediction_formatted': f'${prediction:,.2f}'
            })
        else:
            return jsonify({'success': False, 'error': 'Erreur lors de la prédiction'})
    
    def get_model_info(self):
        """Retourne les informations du modèle"""
        info = self.ml_model.get_model_info()
        if info is None:
            return jsonify({'success': False, 'error': 'Modèle non créé'})
        
        return jsonify({'success': True, 'model_info': info})
    
    def get_training_history(self):
        """Retourne l'historique d'entraînement"""
        history = self.ml_model.get_training_history()
        return jsonify({'success': True, 'history': history})
    
    def get_rf_explanation(self):
        """Retourne une explication du Random Forest"""
        explanation = self.ml_model.explain_random_forest()
        return jsonify({'success': True, 'explanation': explanation})
    
    def get_correlation_matrix(self):
        """Retourne la matrice de corrélation"""
        if not self.is_data_loaded:
            return jsonify({'success': False, 'error': 'Charger les données d\'abord'})
        
        corr = self.data_model.get_correlation_matrix()
        return jsonify({'success': True, 'correlation': corr})
    
    def get_ocean_distribution(self):
        """Retourne la distribution de ocean_proximity"""
        if not self.is_data_loaded:
            return jsonify({'success': False, 'error': 'Charger les données d\'abord'})
        
        dist = self.data_model.get_ocean_proximity_distribution()
        return jsonify({'success': True, 'distribution': dist})
    
    def get_status(self):
        """Retourne le statut de l'application"""
        return jsonify({
            'success': True,
            'status': {
                'data_loaded': self.is_data_loaded,
                'data_prepared': self.is_data_prepared,
                'model_trained': self.is_model_trained,
                'model_exists': self.ml_model.model is not None
            }
        })
