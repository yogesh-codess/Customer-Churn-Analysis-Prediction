"""FastAPI HTTP interface. Start with uvicorn api.main:app --reload."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import load_bundle, predict_customer

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(..., min_length=1)


@lru_cache(maxsize=1)
def get_model() -> dict:
    return load_bundle()


@app.get("/health")
def health() -> dict:
    try:
        get_model()
    except (FileNotFoundError, OSError) as exc:
        return {"status": "model_not_ready", "detail": str(exc)}
    return {"status": "ok"}


@app.get("/features")
def features() -> dict:
    try:
        model = get_model()
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"features": model["features"], "defaults": model["defaults"]}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        return predict_customer(request.features, get_model())
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
