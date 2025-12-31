"""
Inference utilities for Anchor ML.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from ml.data.feature_engineering import batch_extract, extract_features
from ml.models.anomaly_detector import AnomalyDetector, DEVICE as ANOMALY_DEVICE
from ml.models.classifier import ProductivityClassifier, DEVICE as CLASSIFIER_DEVICE
from ml.models.lstm_forecaster import LSTMForecaster, DEVICE as LSTM_DEVICE

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ROOT = Path(__file__).resolve().parents[1]


def load_all_models() -> Tuple[ProductivityClassifier, LSTMForecaster, AnomalyDetector]:
    """Load all models from checkpoints if available."""
    classifier = ProductivityClassifier().to(CLASSIFIER_DEVICE)
    lstm = LSTMForecaster().to(LSTM_DEVICE)
    anomaly = AnomalyDetector().to(ANOMALY_DEVICE)

    classifier_ckpt = ROOT / "checkpoints" / "classifier_best.pth"
    lstm_ckpt = ROOT / "checkpoints" / "lstm_best.pth"
    anomaly_ckpt = ROOT / "checkpoints" / "anomaly_best.pth"

    if classifier_ckpt.exists():
        classifier.load_checkpoint(str(classifier_ckpt))
        LOGGER.info("Loaded classifier checkpoint.")
    if lstm_ckpt.exists():
        lstm.load_checkpoint(str(lstm_ckpt))
        LOGGER.info("Loaded LSTM checkpoint.")
    if anomaly_ckpt.exists():
        anomaly.load_checkpoint(str(anomaly_ckpt))
        LOGGER.info("Loaded anomaly checkpoint.")

    classifier.eval()
    lstm.eval()
    anomaly.eval()
    return classifier, lstm, anomaly


def preprocess_features(raw_input: Dict) -> np.ndarray:
    """
    Normalize incoming request payload into feature vector.

    raw_input can be:
      - telemetry JSON with segments (preferred)
      - already-computed feature dict matching extract_features output keys
    """
    if "segments" in raw_input:
        features = extract_features(raw_input)
    else:
        features = raw_input
    ordered = np.array(
        [
            features.get("category_index_norm", 0.0),
            features.get("hour_of_day_norm", 0.0),
            features.get("day_of_week_norm", 0.0),
            features.get("session_duration_norm", 0.0),
            features.get("tab_switch_rate_norm", 0.0),
            features.get("idle_rate_norm", 0.0),
            features.get("domain_diversity_norm", 0.0),
            features.get("previous_7day_avg_productivity", 0.5),
        ],
        dtype=np.float32,
    )
    return ordered


def postprocess_predictions(model_output) -> float:
    """Convert torch tensors or numpy arrays to Python float."""
    if isinstance(model_output, torch.Tensor):
        return float(model_output.detach().cpu().item())
    if isinstance(model_output, np.ndarray):
        return float(model_output.squeeze().item())
    return float(model_output)

