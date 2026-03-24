import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os


# -----------------------------
# 1. Generate Synthetic Dataset
# -----------------------------
def generate_data(n=1000):
    np.random.seed(42)

    data = pd.DataFrame({
        "age": np.random.randint(18, 60, n),
        "income": np.random.randint(20000, 100000, n),
        "transaction_amount": np.random.randint(100, 5000, n),
        "num_transactions": np.random.randint(1, 50, n),
    })

    # simple rule to create target (fraud or not)
    data["is_fraud"] = (
        (data["transaction_amount"] > 3000) &
        (data["num_transactions"] > 20)
    ).astype(int)

    return data


# -----------------------------
# 2. Train Model
# -----------------------------
def train():
    df = generate_data()

    X = df.drop("is_fraud", axis=1)
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"Model Accuracy: {acc:.4f}")

    return model


# -----------------------------
# 3. Save Model
# -----------------------------
def save_model(model):
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")
    print("Model saved at models/model.pkl")


# -----------------------------
# 4. Run everything
# -----------------------------
if __name__ == "__main__":
    model = train()
    save_model(model)