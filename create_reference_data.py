import os
import pandas as pd
import numpy as np

# Create synthetic reference data since train.csv is missing
base_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(base_dir, "models")
os.makedirs(models_dir, exist_ok=True)

train_path = os.path.join(base_dir, "data", "train.csv")
if os.path.exists(train_path):
    df = pd.read_csv(train_path)
    df["income_per_transaction"] = df["income"] / (df["num_transactions"] + 1)
    df.to_csv(os.path.join(models_dir, "reference_data.csv"), index=False)
else:
    dummy_data = {
        "age": np.random.randint(18, 70, 1000),
        "income": np.random.uniform(20000, 150000, 1000),
        "transaction_amount": np.random.uniform(10, 5000, 1000),
        "num_transactions": np.random.randint(1, 50, 1000)
    }
    df = pd.DataFrame(dummy_data)
    df["income_per_transaction"] = df["income"] / (df["num_transactions"] + 1)
    df.to_csv(os.path.join(models_dir, "reference_data.csv"), index=False)
