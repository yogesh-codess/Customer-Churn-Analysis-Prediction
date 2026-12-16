"""Train, compare and save churn prediction models.

Run: python -m src.train --data data/ecommerce_customer_churn_dataset.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.model import build_pipeline, split_features


def train(data_path: str | Path, output_dir: str | Path = "artifacts") -> dict:
    frame = pd.read_csv(data_path)
    X, y = split_features(frame)
    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("Training requires at least two examples from each class.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    results = {}
    trained = {}
    for kind in ("logistic_regression", "random_forest"):
        pipeline = build_pipeline(X_train, kind)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        results[kind] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "average_precision": float(average_precision_score(y_test, probabilities)),
        }
        trained[kind] = pipeline
    selected = max(results, key=lambda model: (results[model]["f1"], results[model]["recall"]))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": trained[selected], "features": X_train.columns.tolist(),
                 "defaults": _defaults(X_train), "model_type": selected}, destination / "churn_model.joblib")
    report = {"selected_model": selected, "train_rows": len(X_train), "test_rows": len(X_test),
              "class_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
              "models": results}
    (destination / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _defaults(features: pd.DataFrame) -> dict:
    defaults = {}
    for column in features:
        series = features[column].dropna()
        if series.empty:
            defaults[column] = 0 if pd.api.types.is_numeric_dtype(features[column]) else ""
        elif pd.api.types.is_numeric_dtype(features[column]):
            defaults[column] = float(series.median())
        else:
            defaults[column] = str(series.mode().iloc[0])
    return defaults


def main() -> None:
    parser = argparse.ArgumentParser(description="Train customer churn classifiers")
    parser.add_argument("--data", required=True, help="Path to local customer churn CSV")
    parser.add_argument("--output", default="artifacts", help="Model and metrics output folder")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output), indent=2))


if __name__ == "__main__":
    main()
