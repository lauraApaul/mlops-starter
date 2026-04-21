from __future__ import annotations

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent))

import joblib
import pandas as pd

from config import MODEL_PATH


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python src/train.py` first.")
    return joblib.load(MODEL_PATH)


def predict_one(payload: dict) -> dict:
    model = load_model()
    row = pd.DataFrame([payload])
    probability = float(model.predict_proba(row)[0, 1])
    prediction = int(probability >= 0.5)
    return {
        "churn_probability": round(probability, 4),
        "prediction": prediction,
        "label": "churn" if prediction == 1 else "no_churn",
    }
