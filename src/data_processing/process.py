import pandas as pd

def preprocess(data: dict):
    df = pd.DataFrame([data])

    # Example feature engineering
    df["income_per_transaction"] = df["income"] / (df["num_transactions"] + 1)

    return df