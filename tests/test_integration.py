import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from src.predict import load_bundle

@pytest.mark.skipif(not Path("artifacts/churn_model.joblib").exists(), reason="Run training first")
def test_real_model_api_and_dashboard():
    from api.main import app
    bundle = load_bundle()
    report = json.loads(Path("artifacts/metrics.json").read_text())
    assert report["train_rows"] + report["test_rows"] == 7043
    assert report["models"][report["selected_model"]]["roc_auc"] > 0.5
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    response = client.post("/predict", json={"features":bundle["defaults"]})
    assert response.status_code == 200
    assert 0 <= response.json()["churn_probability"] <= 1
    at = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=60)
    assert not at.exception
    at.sidebar.button[0].click().run(timeout=60)
    assert not at.exception
    assert len(at.metric) >= 2
