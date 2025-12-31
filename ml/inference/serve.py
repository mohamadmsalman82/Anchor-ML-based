"""
FastAPI server exposing inference endpoints for Anchor ML models.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, conlist

from ml.inference.utils import load_all_models, postprocess_predictions, preprocess_features
from ml.models.anomaly_detector import DEVICE as ANOMALY_DEVICE
from ml.models.classifier import DEVICE as CLASSIFIER_DEVICE
from ml.models.lstm_forecaster import DEVICE as LSTM_DEVICE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

app = FastAPI(title="Anchor ML Inference", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD_PATH = ROOT / "evaluation" / "anomaly_metrics.json"


class ProductivityRequest(BaseModel):
    features: dict = Field(..., description="Raw telemetry or pre-computed feature dict")


class ForecastRequest(BaseModel):
    history: conlist(float, min_length=1, max_length=7) = Field(..., description="Up to 7 days of scores")


class AnomalyRequest(BaseModel):
    features: dict = Field(..., description="Feature dict matching anomaly detector inputs")


classifier_model = None
lstm_model = None
anomaly_model = None
anomaly_threshold = 0.05


@app.on_event("startup")
def _load_models() -> None:
    global classifier_model, lstm_model, anomaly_model, anomaly_threshold
    classifier_model, lstm_model, anomaly_model = load_all_models()
    if THRESHOLD_PATH.exists():
        with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
            anomaly_threshold = float(metrics.get("threshold", anomaly_threshold))
    LOGGER.info("Models loaded. Using anomaly threshold %.4f", anomaly_threshold)


@app.post("/predict/productivity")
def predict_productivity(request: ProductivityRequest):
    start = time.perf_counter()
    try:
        feature_vec = preprocess_features(request.features)
        tensor = torch.tensor(feature_vec, dtype=torch.float32, device=CLASSIFIER_DEVICE)
        pred_class, confidence = classifier_model.predict(tensor)
    except Exception as exc:  # pragma: no cover - defensive logging
        LOGGER.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    latency_ms = (time.perf_counter() - start) * 1000
    return {
        "is_productive": bool(pred_class),
        "confidence": float(confidence),
        "inference_time_ms": round(latency_ms, 3),
    }


@app.post("/predict/forecast")
def predict_forecast(request: ForecastRequest):
    start = time.perf_counter()
    try:
        next_day = lstm_model.predict_next_day(request.history)
        optimal_hours = _suggest_optimal_hours(next_day)
    except Exception as exc:
        LOGGER.exception("Forecast failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    latency_ms = (time.perf_counter() - start) * 1000
    return {
        "next_day_productivity": float(next_day),
        "optimal_hours": optimal_hours,
        "inference_time_ms": round(latency_ms, 3),
    }


@app.post("/detect/anomaly")
def detect_anomaly(request: AnomalyRequest):
    start = time.perf_counter()
    try:
        features = request.features
        feature_array = np.array(
            [
                features.get("session_duration_variance", 0.0),
                features.get("tab_switch_rate", 0.0),
                features.get("idle_rate", 0.0),
                features.get("domain_diversity", 0.0),
                features.get("avg_segment_duration", 0.0),
                features.get("time_of_day_variance", 0.0),
            ],
            dtype=np.float32,
        )
        score = anomaly_model.get_anomaly_score(feature_array)
        is_anom = score > anomaly_threshold
    except Exception as exc:
        LOGGER.exception("Anomaly detection failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    latency_ms = (time.perf_counter() - start) * 1000
    return {
        "anomaly_score": float(score),
        "is_anomaly": bool(is_anom),
        "threshold": float(anomaly_threshold),
        "inference_time_ms": round(latency_ms, 3),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": all([classifier_model, lstm_model, anomaly_model]),
        "device": {
            "classifier": str(CLASSIFIER_DEVICE),
            "lstm": str(LSTM_DEVICE),
            "anomaly": str(ANOMALY_DEVICE),
        },
    }


def _suggest_optimal_hours(score: float) -> List[int]:
    """Simple heuristic: higher predicted productivity -> recommend core work hours."""
    if score >= 0.7:
        return [9, 10, 11, 14, 15]
    if score >= 0.5:
        return [10, 11, 13, 14]
    return [8, 9, 16]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

