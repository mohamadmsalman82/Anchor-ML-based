"""
Unit tests for Anchor ML components.
"""

from __future__ import annotations

import tempfile
import time

import numpy as np
import torch
from fastapi.testclient import TestClient

from ml.data import feature_engineering
from ml.inference import serve
from ml.models.anomaly_detector import AnomalyDetector
from ml.models.classifier import ProductivityClassifier
from ml.models.lstm_forecaster import LSTMForecaster


def test_classifier_forward_shape():
    model = ProductivityClassifier()
    x = torch.rand(4, 8)
    out = model(x)
    assert out.shape == (4, 1)
    assert (0 <= out).all() and (out <= 1).all()


def test_lstm_forward_shape():
    model = LSTMForecaster()
    x = torch.rand(2, 7, 1)
    out = model(x)
    assert out.shape == (2, 1)


def test_anomaly_reconstruction_shape():
    model = AnomalyDetector()
    x = torch.rand(3, 6)
    recon = model(x)
    assert recon.shape == x.shape


def test_feature_engineering_sample():
    session = {
        "sessionId": "123",
        "segments": [
            {"timestamp": 1_700_000_000, "domain": "github.com", "isIdle": False, "duration_seconds": 120},
            {"timestamp": 1_700_000_120, "domain": "github.com", "isIdle": True, "duration_seconds": 60},
        ],
        "previous_7day_avg_productivity": 0.7,
    }
    feats = feature_engineering.extract_features(session)
    required = [
        "category_index_norm",
        "hour_of_day_norm",
        "day_of_week_norm",
        "session_duration_norm",
        "tab_switch_rate_norm",
        "idle_rate_norm",
        "domain_diversity_norm",
        "previous_7day_avg_productivity",
    ]
    for key in required:
        assert key in feats


def test_checkpoint_save_load():
    model = ProductivityClassifier()
    x = torch.rand(1, 8)
    before = model(x)
    with tempfile.NamedTemporaryFile(suffix=".pth") as tmp:
        model.save_checkpoint(tmp.name)
        new_model = ProductivityClassifier()
        new_model.load_checkpoint(tmp.name, map_location="cpu")
        after = new_model(x)
    assert torch.allclose(before, after, atol=1e-5)


def test_inference_time():
    model = ProductivityClassifier()
    start = time.perf_counter()
    for _ in range(100):
        model.predict(np.zeros(8))
    duration_ms = (time.perf_counter() - start) * 1000
    assert duration_ms < 500  # average <5ms target baseline


def test_api_endpoints():
    with TestClient(serve.app) as client:
        prod_resp = client.post(
            "/predict/productivity", json={"features": {"hour_of_day_norm": 0.5, "day_of_week_norm": 0.5}}
        )
        assert prod_resp.status_code == 200
        forecast_resp = client.post("/predict/forecast", json={"history": [0.6, 0.5, 0.55, 0.58]})
        assert forecast_resp.status_code == 200
        anomaly_resp = client.post(
            "/detect/anomaly",
            json={
                "features": {
                    "session_duration_variance": 5,
                    "tab_switch_rate": 1.2,
                    "idle_rate": 0.1,
                    "domain_diversity": 4,
                    "avg_segment_duration": 10,
                    "time_of_day_variance": 3,
                }
            },
        )
        assert anomaly_resp.status_code == 200


