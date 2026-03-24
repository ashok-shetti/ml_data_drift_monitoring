from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
from src.data_processing.process import preprocess
from src.utils.logger import get_logger
from src.monitoring.drift import load_reference_data, detect_feature_drift
from src.monitoring.alert import log_and_report_drift
from src.monitoring.alert import log_and_report_drift

app = FastAPI(title="ML Drift Monitoring API")

logger = get_logger(__name__)


# -----------------------------
# 1. Request Schema
# -----------------------------
class InputData(BaseModel):
    age: int
    income: float
    transaction_amount: float
    num_transactions: int


# -----------------------------
# 2. Load model & reference data (once)
# -----------------------------
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
REF_DATA_PATH = os.path.join(BASE_DIR, "models", "reference_data.csv")

try:
    model = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Model loading failed: {e}")
    raise e

try:
    reference_data = load_reference_data(REF_DATA_PATH)
    logger.info("Reference data loaded successfully")
except Exception as e:
    logger.error(f"Reference data loading failed: {e}")
    reference_data = None


# -----------------------------
# 3. Health check
# -----------------------------
@app.get("/")
def home():
    return {"message": "API is running"}


# -----------------------------
# 4. Prediction Endpoint
# -----------------------------
@app.post("/predict")
def predict(data: InputData):

    try:
        input_dict = data.dict()
        logger.info(f"Received input: {input_dict}")

        #  Preprocessing layer
        df = preprocess(input_dict)

        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0][1]

        logger.info(f"Prediction: {prediction}, Probability: {probability}")

        #  Drift Detection layer
        drift_report = {}
        if reference_data is not None:
            drift_report = detect_feature_drift(reference_data, df)
            logger.info("Drift check completed")

        return {
            "prediction": int(prediction),
            "fraud_probability": float(probability),
            "drift": drift_report
        }

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction error")