"""Leakage-safe churn classification pipeline and schema helpers."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churned"
DROP_COLUMNS = ("Country", "City")


def split_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET not in data.columns:
        raise ValueError(f"Missing target column: {TARGET}")
    if data[TARGET].isna().any() or not data[TARGET].isin([0, 1]).all():
        raise ValueError("Churned must contain only 0 and 1 with no missing values.")
    features = data.drop(columns=[TARGET, *DROP_COLUMNS], errors="ignore").copy()
    if features.empty or features.shape[1] == 0:
        raise ValueError("No features available for training.")
    return features, data[TARGET].astype(int)


def build_pipeline(features: pd.DataFrame, kind: str = "random_forest") -> Pipeline:
    numerical = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    preprocessing = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numerical),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ],
        remainder="drop",
    )
    if kind == "random_forest":
        estimator = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                            class_weight="balanced", random_state=42, n_jobs=-1)
    elif kind == "logistic_regression":
        estimator = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    else:
        raise ValueError(f"Unknown model type: {kind}")
    return Pipeline([("preprocessing", preprocessing), ("classifier", estimator)])
