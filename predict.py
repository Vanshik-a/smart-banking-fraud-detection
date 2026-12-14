"""Prediction module: loads saved model artefacts and scores transactions."""
import joblib
import pandas as pd
from pathlib import Path

MODEL_DIR = Path(__file__).parent / "models"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

model = joblib.load(MODEL_DIR / "random_forest.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
threshold = float(joblib.load(MODEL_DIR / "threshold.pkl"))


def predict_dataframe(df: pd.DataFrame):
    """Return (fraud_probabilities, labels) for a DataFrame with the 30 features."""
    X = df[FEATURES]                       # enforce training feature order
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]
    labels = ["FRAUD" if p >= threshold else "LEGITIMATE" for p in probs]
    return probs, labels


def predict_transaction(transaction: dict):
    """Score a single transaction given as a dict of the 30 features."""
    df = pd.DataFrame([transaction])
    probs, labels = predict_dataframe(df)
    return float(probs[0]), labels[0]
