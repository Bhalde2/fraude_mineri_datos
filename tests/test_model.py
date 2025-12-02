# src/test_model.py
import joblib
import pandas as pd
import os

def test_model_loading():
    """Verificar que el modelo y preprocesador se cargan correctamente"""
    try:
        # Cargar modelo y preprocesador
        model = joblib.load('../models/fraud_model.pkl')
        preprocessor = joblib.load('../models/preprocessor.pkl')
        
        print("✅ Modelo cargado correctamente")
        print(f"   Tipo: {type(model)}")
        print(f"   Características: {model.n_features_in_}")
        
        print("✅ Preprocesador cargado correctamente")
        
        # Probar con datos de ejemplo
        sample_data = {
            'amount': 250.0,
            'location': 'Norte',
            'previous_attempts': 2,
            'operation_type': 'online',
            'user_age': 35,
            'device_type': 'mobile',
            'timestamp': '2024-01-15 14:30:00'
        }
        
        df_sample = pd.DataFrame([sample_data])
        df_sample['timestamp'] = pd.to_datetime(df_sample['timestamp'])
        df_sample['hour'] = df_sample['timestamp'].dt.hour
        df_sample['day_of_week'] = df_sample['timestamp'].dt.dayofweek
        df_sample['is_weekend'] = (df_sample['day_of_week'] >= 5).astype(int)
        df_sample['is_night'] = ((df_sample['hour'] >= 22) | (df_sample['hour'] <= 6)).astype(int)
        
        X_sample = preprocessor.transform(df_sample)
        prediction = model.predict(X_sample)
        probability = model.predict_proba(X_sample)[0, 1]
        
        print(f"🔍 Prueba de predicción:")
        print(f"   Datos: {sample_data}")
        print(f"   Predicción: {'FRAUDE' if prediction[0] == 1 else 'LEGÍTIMA'}")
        print(f"   Probabilidad de fraude: {probability:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error cargando el modelo: {e}")
        return False

if __name__ == "__main__":
    test_model_loading()
