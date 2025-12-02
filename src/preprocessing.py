# src/preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

class FraudDataPreprocessor:
    def __init__(self):
        self.preprocessor = None
        self.feature_names = None
        
    def fit_transform(self, df):
        # Seleccionar características
        features = ['amount', 'previous_attempts', 'user_age', 'hour', 'day_of_week', 
                   'is_weekend', 'location', 'operation_type', 'device_type']
        
        X = df[features]
        y = df['is_fraud']
        
        # Definir transformaciones
        numeric_features = ['amount', 'previous_attempts', 'user_age', 'hour', 'day_of_week', 'is_weekend']
        categorical_features = ['location', 'operation_type', 'device_type']
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
            ])
        
        X_processed = self.preprocessor.fit_transform(X)
        self.feature_names = numeric_features + list(
            self.preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
        )
        
        return X_processed, y
    
    def transform(self, df):
        features = ['amount', 'previous_attempts', 'user_age', 'hour', 'day_of_week', 
                   'is_weekend', 'location', 'operation_type', 'device_type']
        X = df[features]
        return self.preprocessor.transform(X)
    
    def save(self, path):
        joblib.dump(self.preprocessor, path)
    
    def load(self, path):
        self.preprocessor = joblib.load(path)