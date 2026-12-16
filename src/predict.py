"""Shared prediction interface for the API and dashboard."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

DEFAULT_MODEL = Path("artifacts/churn_model.joblib")


def load_bundle(path: str | Path = DEFAULT_MODEL) -> dict:
    filename = Path(path)
    if not filename.exists():
        raise FileNotFoundError(f"Trained model not found at {filename}. Run python -m src.train first.")
    return joblib.load(filename)  # Load only files created locally by this project; pickle is not safe for untrusted data.


def predict_customer(values: dict, bundle: dict) -> dict:
    expected = bundle["features"]
    unknown = set(values) - set(expected)
    if unknown:
        raise ValueError(f"Unknown fields: {', '.join(sorted(unknown))}")
    if not values:
        raise ValueError("Provide at least one customer feature.")
    defaults = bundle["defaults"]
    record = {column: values.get(column, defaults[column]) for column in expected}
    probability = float(bundle["pipeline"].predict_proba(pd.DataFrame([record]))[0, 1])
    return {"churn_probability": round(probability, 4), "prediction": int(probability >= 0.5),
            "risk": "High" if probability >= 0.7 else "Medium" if probability >= 0.4 else "Low"}
