"""
Evaluation utilities for Anchor ML models.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.data.feature_engineering import ALL_CATEGORIES
from ml.models.anomaly_detector import AnomalyDetector, DEVICE as ANOMALY_DEVICE
from ml.models.classifier import ProductivityClassifier, DEVICE as CLASSIFIER_DEVICE
from ml.models.lstm_forecaster import LSTMForecaster
from ml.training.hyperparameters import ANOMALY_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "labeled_sessions.csv"


def _normalize_column(values: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    return np.clip((values - min_val) / (max_val - min_val), 0.0, 1.0)


def _prepare_classifier_data(df: pd.DataFrame):
    cat_idx = df["domain_category"].apply(lambda x: ALL_CATEGORIES.index(x) if x in ALL_CATEGORIES else ALL_CATEGORIES.index("other"))
    features = np.stack(
        [
            cat_idx / (len(ALL_CATEGORIES) - 1),
            _normalize_column(df["hour_of_day"].values, 0, 23),
            _normalize_column(df["day_of_week"].values, 0, 6),
            _normalize_column(df["session_duration_minutes"].values, 5, 180),
            _normalize_column(df["tab_switch_rate"].values, 0.1, 5.0),
            _normalize_column(df["idle_rate"].values, 0.0, 0.8),
            _normalize_column(df["domain_diversity"].values, 1, 20),
            np.clip(df["previous_7day_avg_productivity"].values, 0.0, 1.0),
        ],
        axis=1,
    ).astype(np.float32)
    labels = df["is_productive"].astype(int).values
    return features, labels


def evaluate_classifier() -> Dict:
    df = pd.read_csv(DATA_PATH)
    features, labels = _prepare_classifier_data(df)
    model = ProductivityClassifier().to(CLASSIFIER_DEVICE)
    ckpt = ROOT / "checkpoints" / "classifier_best.pth"
    if ckpt.exists():
        model.load_checkpoint(str(ckpt))
    model.eval()

    with torch.no_grad():
        tensor = torch.tensor(features, device=CLASSIFIER_DEVICE)
        probs = model(tensor).squeeze().cpu().numpy()
        preds = (probs >= 0.5).astype(int)

    start = time.perf_counter()
    for _ in range(1000):
        model.predict(features[0])
    inference_time_ms = (time.perf_counter() - start) / 1000 * 1000

    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
        "avg_inference_time_ms": float(inference_time_ms),
    }
    LOGGER.info("Classifier metrics: %s", metrics)
    return metrics


def evaluate_lstm() -> Dict:
    # Reuse training metrics if present
    metrics_path = ROOT / "evaluation" / "lstm_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            stored = json.load(f)
            LOGGER.info("Loaded stored LSTM metrics.")
            return stored.get("test", stored)

    # Fallback dummy evaluation using a simple sequence
    model = LSTMForecaster().to(CLASSIFIER_DEVICE)
    ckpt = ROOT / "checkpoints" / "lstm_best.pth"
    if ckpt.exists():
        model.load_checkpoint(str(ckpt))
    model.eval()
    history = [0.6] * 7
    start = time.perf_counter()
    for _ in range(200):
        model.predict_next_day(history)
    inference_time_ms = (time.perf_counter() - start) / 200 * 1000
    return {"mae": None, "rmse": None, "r2": None, "avg_inference_time_ms": float(inference_time_ms)}


def evaluate_anomaly() -> Dict:
    df = pd.read_csv(DATA_PATH)
    normal_df = df[df["is_productive"] == 1]
    anomalous_df = df[df["is_productive"] == 0]
    feature_cols = [
        "session_duration_variance",
        "tab_switch_rate",
        "idle_rate",
        "domain_diversity",
        "avg_segment_duration",
        "time_of_day_variance",
    ]
    normal = normal_df[feature_cols].values.astype(np.float32)
    anomalous = anomalous_df[feature_cols].values.astype(np.float32)

    model = AnomalyDetector().to(ANOMALY_DEVICE)
    ckpt = ROOT / "checkpoints" / "anomaly_best.pth"
    if ckpt.exists():
        model.load_checkpoint(str(ckpt))
    model.eval()

    threshold = None
    metrics_path = ROOT / "evaluation" / "anomaly_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            threshold = json.load(f).get("threshold")
    threshold = threshold or 0.05

    def scores(arr):
        return np.array([model.get_anomaly_score(sample) for sample in arr])

    normal_scores = scores(normal)
    anomalous_scores = scores(anomalous)
    fp_rate = float(np.mean(normal_scores > threshold))
    tp_rate = float(np.mean(anomalous_scores > threshold))

    baseline_fp = float(np.mean(normal_df["idle_rate"] > 0.4))
    fp_reduction = (baseline_fp - fp_rate) / baseline_fp if baseline_fp > 0 else 0.0

    metrics = {
        "fp_rate": fp_rate,
        "tp_rate": tp_rate,
        "fp_reduction_vs_baseline": fp_reduction,
        "threshold": threshold,
    }
    LOGGER.info("Anomaly metrics: %s", metrics)
    return metrics


def main():
    results = {
        "classifier": evaluate_classifier(),
        "lstm": evaluate_lstm(),
        "anomaly": evaluate_anomaly(),
    }
    out_path = ROOT / "evaluation" / "aggregate_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    LOGGER.info("Saved aggregate metrics to %s", out_path)


if __name__ == "__main__":
    main()

