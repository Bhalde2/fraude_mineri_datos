# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_endpoint():
    transaction_data = {
        "amount": 150.0,
        "location": "Norte",
        "previous_attempts": 2,
        "operation_type": "online",
        "user_age": 35,
        "device_type": "mobile",
        "timestamp": "2024-01-15T14:30:00"
    }
    
    response = client.post("/predict", json=transaction_data)
    assert response.status_code == 200
    
    data = response.json()
    assert "is_fraud" in data
    assert "fraud_probability" in data
    assert "risk_level" in data
    assert data["fraud_probability"] >= 0
    assert data["fraud_probability"] <= 1