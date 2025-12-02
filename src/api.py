from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np
from datetime import datetime
import os

app = FastAPI(title="Fraud Detection API", 
              description="API para detección de transacciones fraudulentas")

# === CARGA DEL MODELO CON RUTAS ABSOLUTAS ===

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "models"))

MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.pkl")
PREP_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")

print("🔍 Buscando modelo en:", MODEL_PATH)
print("🔍 Buscando preprocesador en:", PREP_PATH)

try:
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREP_PATH)
    print("✅ Modelo cargado correctamente")
except Exception as e:
    print("⚠️  Modelo no encontrado:", e)
    model = None
    preprocessor = None

# === MODELOS DE ENTRADA/SALIDA ===

class Transaction(BaseModel):
    amount: float
    location: str
    previous_attempts: int
    operation_type: str
    user_age: int
    device_type: str
    timestamp: str

class PredictionResult(BaseModel):
    is_fraud: bool
    fraud_probability: float
    risk_level: str

# === RUTAS ===

@app.get("/")
def read_root():
    return {"message": "Fraud Detection API - Usa /predict para verificar transacciones"}

@app.post("/predict", response_model=PredictionResult)
def predict_fraud(transaction: Transaction):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado")
    
    try:
        trans_time = pd.to_datetime(transaction.timestamp)
        
        transaction_data = {
            'amount': [transaction.amount],
            'location': [transaction.location],
            'previous_attempts': [transaction.previous_attempts],
            'operation_type': [transaction.operation_type],
            'user_age': [transaction.user_age],
            'device_type': [transaction.device_type],
            'hour': [trans_time.hour],
            'day_of_week': [trans_time.dayofweek],
            'is_weekend': [1 if trans_time.dayofweek in [5, 6] else 0]
        }
        
        df = pd.DataFrame(transaction_data)
        
        X_processed = preprocessor.transform(df)
        probability = model.predict_proba(X_processed)[0, 1]
        
        is_fraud = probability > 0.5
        risk_level = "Bajo" if probability < 0.3 else "Medio" if probability < 0.7 else "Alto"
        
        return PredictionResult(
            is_fraud=is_fraud,
            fraud_probability=float(probability),
            risk_level=risk_level
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error procesando transacción: {str(e)}")

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
