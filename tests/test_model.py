"""Small data tests: no original dataset required."""
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.model import build_pipeline, split_features
from src.predict import predict_customer


def sample_data():
    return pd.DataFrame({
        "Age": [20, 30, None, 45, 53, 60, 22, 24, 38, 48, 52, 65],
        "Login_Frequency": [12, 15, 3, 8, 2, 1, 17, 18, 6, 3, 2, 1],
        "Gender": ["Male", "Female"] * 6,
        "Signup_Quarter": ["Q1", "Q2", "Q3"] * 4,
        "Country": ["India"] * 12,
        "City": ["Pune"] * 12,
        "Churned": [0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1],
    })


def test_split_removes_target_and_geographical_columns():
    X, y = split_features(sample_data())
    assert "Churned" not in X.columns
    assert "Country" not in X.columns
    assert "City" not in X.columns
    assert len(X) == len(y) == 12


@pytest.mark.parametrize("kind", ["logistic_regression", "random_forest"])
def test_pipeline_handles_missing_and_unseen_categories(kind):
    X, y = split_features(sample_data())
    pipeline = build_pipeline(X, kind)
    pipeline.fit(X, y)
    altered = X.head(1).copy()
    altered["Signup_Quarter"] = "Unknown quarter"
    assert 0 <= pipeline.predict_proba(altered)[0, 1] <= 1


def test_inference_rejects_unexpected_features():
    with pytest.raises(ValueError, match="Unknown fields"):
        predict_customer({"not_a_column": 1}, {"features": ["Age"], "defaults": {"Age": 30}})


def test_target_must_be_binary():
    data = sample_data()
    data.loc[0, "Churned"] = 3
    with pytest.raises(ValueError, match="0 and 1"):
        split_features(data)
