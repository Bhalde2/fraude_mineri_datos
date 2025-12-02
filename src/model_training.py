# src/model_training.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Agregar el directorio actual al path para importaciones
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from preprocessing import FraudDataPreprocessor
except ImportError:
    # Definir la clase aquí si no puede importar
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    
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
            
            # Obtener nombres de características
            numeric_names = numeric_features
            categorical_names = self.preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
            self.feature_names = list(numeric_names) + list(categorical_names)
            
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

def train_model():
    print("INICIANDO ENTRENAMIENTO DEL MODELO...")
    print("=" * 60)
    
    # Crear carpetas necesarias
    os.makedirs('models', exist_ok=True)
    os.makedirs('docs', exist_ok=True)
    
    try:
        # Cargar datos
        print("Cargando datos...")
        df = pd.read_csv('data/synthetic_fraud_data.csv')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        print(f"   Datos cargados: {len(df):,} registros")
        print(f"   Fraudes: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
        
        # Preprocesar
        preprocessor = FraudDataPreprocessor()
        X, y = preprocessor.fit_transform(df)
        
        # Split datos
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"   Entrenamiento: {X_train.shape[0]:,} muestras")
        print(f"   Prueba: {X_test.shape[0]:,} muestras")
        
        # Entrenar modelo
        print("Entrenando modelo Random Forest...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        )
        
        model.fit(X_train, y_train)
        
        # Evaluar
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calcular métricas
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        accuracy = (y_pred == y_test).mean()
        
        print("\n" + "=" * 60)
        print("METRICAS DEL MODELO ENTRENADO")
        print("=" * 60)
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"Accuracy: {accuracy:.4f}")
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        fraud_precision = report['1']['precision']
        fraud_recall = report['1']['recall']
        fraud_f1 = report['1']['f1-score']
        
        print(f"\nMetricas de Fraude:")
        print(f"   - Precision: {fraud_precision:.3f}")
        print(f"   - Recall:    {fraud_recall:.3f}") 
        print(f"   - F1-Score:  {fraud_f1:.3f}")
        
        # Matriz de confusión
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Fraude', 'Fraude'],
                    yticklabels=['No Fraude', 'Fraude'])
        plt.title('Matriz de Confusion')
        plt.ylabel('Real')
        plt.xlabel('Predicho')
        plt.tight_layout()
        plt.savefig('docs/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Importancia de características
        if hasattr(preprocessor, 'feature_names') and preprocessor.feature_names:
            feature_importance = pd.DataFrame({
                'feature': preprocessor.feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\nTop 5 caracteristicas mas importantes:")
            for i, row in feature_importance.head(5).iterrows():
                print(f"   {row['feature']}: {row['importance']:.4f}")
        
        # Guardar modelo y preprocessor
        print("\nGuardando modelo...")
        joblib.dump(model, 'models/fraud_model.pkl')
        preprocessor.save('models/preprocessor.pkl')
        
        # Verificar que se guardaron
        model_size = os.path.getsize('models/fraud_model.pkl')
        preprocessor_size = os.path.getsize('models/preprocessor.pkl')
        
        print(f"   Modelo guardado: {model_size:,} bytes")
        print(f"   Preprocesador guardado: {preprocessor_size:,} bytes")
        
        print("\n" + "=" * 60)
        print("ENTRENAMIENTO COMPLETADO EXITOSAMENTE!")
        print("=" * 60)
        
        return {
            'success': True,
            'roc_auc': roc_auc,
            'accuracy': accuracy,
            'fraud_precision': fraud_precision,
            'fraud_recall': fraud_recall,
            'fraud_f1': fraud_f1,
            'model_size': model_size
        }
        
    except Exception as e:
        print(f"\nERROR DURANTE EL ENTRENAMIENTO:")
        print(f"   {str(e)}")
        return {
            'success': False,
            'error': str(e)
        }

if __name__ == "__main__":
    result = train_model()
    if not result['success']:
        sys.exit(1)