from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_predict():
    response = client.post("/predict", json={
        "age": 30,
        "income": 50000,
        "transaction_amount": 3000,
        "num_transactions": 10
    })

    assert response.status_code == 200
    data = response.json()

    assert "prediction" in data
    assert "fraud_probability" in data