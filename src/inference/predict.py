import joblib
from src.data_processing.process import preprocess

# -----------------------------
# 1. Load model ONCE
# -----------------------------
model = joblib.load("models/model.pkl")


# -----------------------------
# 2. Predict Function
# -----------------------------
def predict(input_data: dict):

    df = preprocess(input_data)

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return {
        "prediction": int(prediction),
        "fraud_probability": float(probability)
    }