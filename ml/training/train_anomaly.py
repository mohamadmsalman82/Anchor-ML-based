"""
Training script for the anomaly detector autoencoder.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from ml.models.anomaly_detector import AnomalyDetector, DEVICE
from ml.training.hyperparameters import ANOMALY_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "labeled_sessions.csv"
CHECKPOINT_PATH = Path(__file__).resolve().parents[1] / "checkpoints" / "anomaly_best.pth"
METRICS_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "anomaly_metrics.json"

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

FEATURE_COLS = [
    "session_duration_variance",
    "tab_switch_rate",
    "idle_rate",
    "domain_diversity",
    "avg_segment_duration",
    "time_of_day_variance",
]

RANGES = {
    "session_duration_variance": (0.5, 60.0),
    "tab_switch_rate": (0.1, 5.0),
    "idle_rate": (0.0, 0.8),
    "domain_diversity": (1, 20),
    "avg_segment_duration": (1.0, 60.0),
    "time_of_day_variance": (0.5, 12.0),
}


def _normalize(df: pd.DataFrame) -> np.ndarray:
    arr = []
    for col in FEATURE_COLS:
        min_v, max_v = RANGES[col]
        norm = np.clip((df[col].values - min_v) / (max_v - min_v), 0.0, 1.0)
        arr.append(norm)
    return np.stack(arr, axis=1).astype(np.float32)


def _reconstruction_errors(model: AnomalyDetector, loader: DataLoader, criterion: nn.Module):
    model.eval()
    errors = []
    with torch.no_grad():
        for batch_x in loader:
            batch_x = batch_x[0].to(DEVICE)
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            errors.extend(loss.mean(dim=1).cpu().numpy().tolist())
    return np.array(errors)


def train():
    df = pd.read_csv(DATA_PATH)
    normal_df = df[df["is_productive"] == 1].reset_index(drop=True)
    anomalous_df = df[df["is_productive"] == 0].reset_index(drop=True)

    normal_features = _normalize(normal_df)
    anomalous_features = _normalize(anomalous_df)

    train_ds = TensorDataset(torch.tensor(normal_features))
    train_loader = DataLoader(train_ds, batch_size=ANOMALY_CONFIG["batch_size"], shuffle=True)

    model = AnomalyDetector().to(DEVICE)
    criterion = nn.MSELoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=ANOMALY_CONFIG["learning_rate"])

    for epoch in range(ANOMALY_CONFIG["epochs"]):
        model.train()
        epoch_losses = []
        for (batch_x,) in tqdm(
            train_loader, desc=f"Anomaly Epoch {epoch+1}/{ANOMALY_CONFIG['epochs']}", leave=False
        ):
            batch_x = batch_x.to(DEVICE)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x).mean()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        LOGGER.info("Epoch %d - train_loss=%.4f", epoch + 1, float(np.mean(epoch_losses)))

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)

    # Threshold from training reconstruction errors
    train_errors = _reconstruction_errors(model, train_loader, criterion)
    threshold = float(np.percentile(train_errors, ANOMALY_CONFIG["threshold_percentile"]))

    # Evaluate on anomalous vs normal
    normal_loader = DataLoader(TensorDataset(torch.tensor(normal_features)), batch_size=ANOMALY_CONFIG["batch_size"])
    anomalous_loader = DataLoader(
        TensorDataset(torch.tensor(anomalous_features)), batch_size=ANOMALY_CONFIG["batch_size"]
    )
    normal_errors = _reconstruction_errors(model, normal_loader, criterion)
    anomalous_errors = _reconstruction_errors(model, anomalous_loader, criterion)

    fp_rate = float(np.mean(normal_errors > threshold))
    tp_rate = float(np.mean(anomalous_errors > threshold))

    # Baseline: simple idle threshold
    baseline_threshold = 0.4
    baseline_fp = float(np.mean(normal_df["idle_rate"] > baseline_threshold))
    fp_reduction = (baseline_fp - fp_rate) / baseline_fp if baseline_fp > 0 else 0.0

    metrics = {
        "threshold": threshold,
        "fp_rate": fp_rate,
        "tp_rate": tp_rate,
        "fp_reduction_vs_baseline": fp_reduction,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    LOGGER.info("Anomaly metrics: %s", metrics)
    return metrics


if __name__ == "__main__":
    train()

