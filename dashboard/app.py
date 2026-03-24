import streamlit as st
import requests
import os

st.set_page_config(page_title="ML Monitoring Dashboard", layout="wide")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.title("🚀 ML Data Drift & Prediction Dashboard")


# -----------------------------
# 1. User Input Section
# -----------------------------
st.sidebar.header("Input Features")

age = st.sidebar.slider("Age", 18, 70, 30)
income = st.sidebar.number_input("Income", 20000, 150000, 50000)
transaction_amount = st.sidebar.number_input("Transaction Amount", 100, 10000, 3000)
num_transactions = st.sidebar.slider("Number of Transactions", 1, 100, 10)


# -----------------------------
# 2. Prediction Section
# -----------------------------
st.subheader("🔍 Prediction")

if st.button("Predict"):

    input_data = {
        "age": age,
        "income": income,
        "transaction_amount": transaction_amount,
        "num_transactions": num_transactions
    }

    try:
        response = requests.post(f"{API_URL}/predict", json=input_data)

        if response.status_code == 200:
            result = response.json()

            st.success(f"Prediction: {'Fraud' if result['prediction'] == 1 else 'Not Fraud'}")
            st.info(f"Fraud Probability: {result['fraud_probability']:.2f}")

        else:
            st.error("API error")

    except Exception as e:
        st.error("API not running. Start FastAPI first!")


# -----------------------------
# 3. Drift Report Section
# -----------------------------
st.subheader("📊 Data Drift Report")

report_path = "reports/drift_report.html"

if os.path.exists(report_path):
    with open(report_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    st.components.v1.html(html_content, height=600, scrolling=True)
else:
    st.warning("Drift report not found. Run drift script first.")
