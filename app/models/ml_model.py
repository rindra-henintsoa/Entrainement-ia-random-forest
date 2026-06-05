"""
MODEL - Gestion du modèle Machine Learning
Responsable de l'entraînement, évaluation et prédiction avec Random Forest
"""

import numpy as np
import pickle
import time
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

class MLModel:
    """Modèle pour gérer le Random Forest et l'entraînement"""
    
    def __init__(self):
        self.model = None
        self.training_history = []
        self.feature_importance = None
        self.best_params = None
        
    def create_model(self, n_estimators=100, max_depth=10, 
                    min_samples_split=2, min_samples_leaf=1,
                    max_features='sqrt', random_state=42):
        """Crée un nouveau modèle Random Forest"""
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=-1
        )
        
        return {
            'success': True,
            'params': self.model.get_params()
        }
    
    def train(self, X_train, y_train, X_test, y_test):
        """Entraîne le modèle et retourne les métriques"""
        if self.model is None:
            return {'success': False, 'error': 'Modèle non créé'}
        
        try:
            start_time = time.time()
            
            # Entraînement
            self.model.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # Prédictions
            y_train_pred = self.model.predict(X_train)
            y_test_pred = self.model.predict(X_test)
            
            # Métriques
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            train_mae = mean_absolute_error(y_train, y_train_pred)
            test_mae = mean_absolute_error(y_test, y_test_pred)
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            
            # Importance des features
            self.feature_importance = self.model.feature_importances_
            
            # Historique
            history_entry = {
                'timestamp': time.time(),
                'params': self.model.get_params(),
                'train_rmse': float(train_rmse),
                'test_rmse': float(test_rmse),
                'train_r2': float(train_r2),
                'test_r2': float(test_r2),
                'training_time': float(training_time)
            }
            self.training_history.append(history_entry)
            
            return {
                'success': True,
                'train_rmse': float(train_rmse),
                'test_rmse': float(test_rmse),
                'train_mae': float(train_mae),
                'test_mae': float(test_mae),
                'train_r2': float(train_r2),
                'test_r2': float(test_r2),
                'training_time': float(training_time),
                'n_estimators': self.model.n_estimators,
                'n_trees': len(self.model.estimators_)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_feature_importance(self, feature_names, top_n=10):
        """Retourne l'importance des features"""
        if self.feature_importance is None:
            return None
        
        importance_dict = {
            name: float(importance) 
            for name, importance in zip(feature_names, self.feature_importance)
        }
        
        # Trier par importance
        sorted_importance = sorted(
            importance_dict.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return {
            'all': dict(sorted_importance),
            'top': dict(sorted_importance[:top_n])
        }
    
    def predict(self, X):
        """Fait une prédiction"""
        if self.model is None:
            return None
        
        try:
            prediction = self.model.predict(X)
            return float(prediction[0])
        except Exception as e:
            return None
    
    def cross_validate(self, X_train, y_train, cv=5):
        """Effectue une validation croisée"""
        if self.model is None:
            return {'success': False, 'error': 'Modèle non créé'}
        
        try:
            scores = cross_val_score(
                self.model, X_train, y_train,
                cv=cv,
                scoring='neg_mean_squared_error',
                n_jobs=-1
            )
            
            rmse_scores = np.sqrt(-scores)
            
            return {
                'success': True,
                'mean_rmse': float(rmse_scores.mean()),
                'std_rmse': float(rmse_scores.std()),
                'min_rmse': float(rmse_scores.min()),
                'max_rmse': float(rmse_scores.max()),
                'all_scores': [float(s) for s in rmse_scores]
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def optimize(self, X_train, y_train, param_grid=None, cv=3):
        """Optimise les hyperparamètres avec GridSearchCV"""
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 150],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        
        try:
            start_time = time.time()
            
            grid_search = GridSearchCV(
                RandomForestRegressor(random_state=42, n_jobs=-1),
                param_grid=param_grid,
                cv=cv,
                scoring='neg_mean_squared_error',
                verbose=0,
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            optimization_time = time.time() - start_time
            
            self.model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
            self.feature_importance = self.model.feature_importances_
            
            return {
                'success': True,
                'best_params': self.best_params,
                'best_score': float(np.sqrt(-grid_search.best_score_)),
                'optimization_time': float(optimization_time),
                'n_combinations': len(grid_search.cv_results_['params'])
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_training_history(self):
        """Retourne l'historique d'entraînement"""
        return self.training_history
    
    def get_model_info(self):
        """Retourne les informations du modèle"""
        if self.model is None:
            return None
        
        return {
            'type': 'RandomForestRegressor',
            'n_estimators': self.model.n_estimators,
            'max_depth': self.model.max_depth,
            'min_samples_split': self.model.min_samples_split,
            'min_samples_leaf': self.model.min_samples_leaf,
            'max_features': self.model.max_features,
            'n_features_in': int(self.model.n_features_in_) if hasattr(self.model, 'n_features_in_') else None,
            'n_trees': len(self.model.estimators_) if hasattr(self.model, 'estimators_') else 0
        }
    
    def save_model(self, filename='model.pkl'):
        """Sauvegarde le modèle"""
        if self.model is not None:
            with open(filename, 'wb') as f:
                pickle.dump(self.model, f)
            return True
        return False
    
    def load_model(self, filename='model.pkl'):
        """Charge le modèle"""
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                self.model = pickle.load(f)
            if hasattr(self.model, 'feature_importances_'):
                self.feature_importance = self.model.feature_importances_
            return True
        return False
    
    def explain_random_forest(self):
        """Retourne une explication pédagogique du Random Forest"""
        return {
            'definition': "Random Forest est un ensemble d'arbres de décision qui votent pour faire une prédiction",
            'how_it_works': [
                "1. Créer plusieurs arbres de décision (n_estimators)",
                "2. Chaque arbre est entraîné sur un sous-ensemble aléatoire des données (bagging)",
                "3. Chaque arbre utilise un sous-ensemble aléatoire de features à chaque split",
                "4. Pour prédire, chaque arbre fait sa prédiction",
                "5. La prédiction finale est la moyenne de toutes les prédictions"
            ],
            'key_parameters': {
                'n_estimators': "Nombre d'arbres dans la forêt (plus = mieux mais plus lent)",
                'max_depth': "Profondeur maximale de chaque arbre (contrôle l'overfitting)",
                'min_samples_split': "Nombre minimum d'échantillons pour créer un split",
                'min_samples_leaf': "Nombre minimum d'échantillons dans une feuille",
                'max_features': "Nombre de features à considérer pour chaque split"
            },
            'advantages': [
                "Très performant sur beaucoup de problèmes",
                "Robuste à l'overfitting",
                "Gère bien les données bruitées",
                "Fournit l'importance des features",
                "Pas besoin de normalisation des données"
            ],
            'disadvantages': [
                "Peut être lent avec beaucoup d'arbres",
                "Moins interprétable qu'un seul arbre",
                "Peut être gourmand en mémoire"
            ]
        }
