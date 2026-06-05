"""
MODEL - Gestion des données
Responsable du chargement, préparation et persistance des données
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

class DataModel:
    """Modèle pour gérer les données du projet"""
    
    def __init__(self, data_path='1553768847-housing.csv'):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.preprocessor = None
        self.feature_names = None
        
    def load_data(self):
        """Charge les données depuis le fichier CSV"""
        try:
            self.df = pd.read_csv(self.data_path)
            return {
                'success': True,
                'rows': len(self.df),
                'columns': len(self.df.columns),
                'columns_list': self.df.columns.tolist()
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_data_info(self):
        """Retourne les informations sur les données"""
        if self.df is None:
            return None
        
        return {
            'shape': self.df.shape,
            'missing_values': self.df.isnull().sum().to_dict(),
            'dtypes': self.df.dtypes.astype(str).to_dict(),
            'description': self.df.describe().to_dict(),
            'head': self.df.head(10).to_dict('records'),
            'target_stats': {
                'min': float(self.df['median_house_value'].min()),
                'max': float(self.df['median_house_value'].max()),
                'mean': float(self.df['median_house_value'].mean()),
                'median': float(self.df['median_house_value'].median()),
                'std': float(self.df['median_house_value'].std())
            }
        }
    
    def prepare_data(self, test_size=0.2, random_state=42):
        """Prépare les données pour l'entraînement"""
        if self.df is None:
            return {'success': False, 'error': 'Données non chargées'}
        
        try:
            # Séparation features et cible
            X = self.df.drop('median_house_value', axis=1)
            y = self.df['median_house_value']
            
            # Feature Engineering
            X['rooms_per_household'] = X['total_rooms'] / X['households']
            X['bedrooms_per_room'] = X['total_bedrooms'] / X['total_rooms']
            X['population_per_household'] = X['population'] / X['households']
            X.replace([np.inf, -np.inf], np.nan, inplace=True)
            
            # Identification des colonnes
            numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
            categorical_features = X.select_dtypes(include=['object']).columns.tolist()
            
            # Pipeline de prétraitement
            numerical_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])
            
            categorical_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])
            
            self.preprocessor = ColumnTransformer([
                ('num', numerical_pipeline, numerical_features),
                ('cat', categorical_pipeline, categorical_features)
            ])
            
            # Division train/test
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
            
            # Application des transformations
            X_train_prepared = self.preprocessor.fit_transform(self.X_train)
            X_test_prepared = self.preprocessor.transform(self.X_test)
            
            # Récupération des noms de features
            cat_feature_names = self.preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_features)
            self.feature_names = list(numerical_features) + list(cat_feature_names)
            
            return {
                'success': True,
                'train_size': len(self.X_train),
                'test_size': len(self.X_test),
                'num_features': len(numerical_features),
                'cat_features': len(categorical_features),
                'total_features': len(self.feature_names),
                'feature_names': self.feature_names
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_train_test_data(self):
        """Retourne les données préparées"""
        if self.preprocessor is None:
            return None
        
        X_train_prepared = self.preprocessor.transform(self.X_train)
        X_test_prepared = self.preprocessor.transform(self.X_test)
        
        return {
            'X_train': X_train_prepared,
            'X_test': X_test_prepared,
            'y_train': self.y_train.values,
            'y_test': self.y_test.values
        }
    
    def save_preprocessor(self, filename='preprocessor.pkl'):
        """Sauvegarde le preprocessor"""
        if self.preprocessor is not None:
            with open(filename, 'wb') as f:
                pickle.dump(self.preprocessor, f)
            return True
        return False
    
    def load_preprocessor(self, filename='preprocessor.pkl'):
        """Charge le preprocessor"""
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                self.preprocessor = pickle.load(f)
            return True
        return False
    
    def get_correlation_matrix(self):
        """Retourne la matrice de corrélation"""
        if self.df is None:
            return None
        
        numeric_df = self.df.select_dtypes(include=[np.number])
        return numeric_df.corr().to_dict()
    
    def get_ocean_proximity_distribution(self):
        """Retourne la distribution de ocean_proximity"""
        if self.df is None:
            return None
        
        return self.df['ocean_proximity'].value_counts().to_dict()
