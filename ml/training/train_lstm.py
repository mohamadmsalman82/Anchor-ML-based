"""
Training script for the LSTM forecaster.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from ml.models.lstm_forecaster import LSTMForecaster, DEVICE
from ml.training.hyperparameters import LSTM_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

CHECKPOINT_PATH = Path(__file__).resolve().parents[1] / "checkpoints" / "lstm_best.pth"
METRICS_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "lstm_metrics.json"

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


def _generate_user_series(days: int = 30) -> np.ndarray:
    base = np.random.uniform(0.4, 0.7)
    trend = np.linspace(0, 0.1, days)
    weekly_cycle = np.array([0.0 if (i % 7) < 5 else -0.1 for i in range(days)])
    noise = np.random.normal(0, 0.1, size=days)
    series = np.clip(base + trend + weekly_cycle + noise, 0.0, 1.0)
    return series


def _create_sequences(series: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for start in range(0, len(series) - seq_len):
        end = start + seq_len
        xs.append(series[start:end])
        ys.append(series[end])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def _build_dataset(num_users: int = 1000, days: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    all_x, all_y = [], []
    for _ in range(num_users):
        series = _generate_user_series(days=days)
        x, y = _create_sequences(series, LSTM_CONFIG["sequence_length"])
        all_x.append(x)
        all_y.append(y)
    X = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)
    return X, y


def _split_data(X: np.ndarray, y: np.ndarray):
    total = len(X)
    train_end = int(total * 0.7)
    val_end = int(total * 0.85)
    return (X[:train_end], y[:train_end]), (X[train_end:val_end], y[train_end:val_end]), (X[val_end:], y[val_end:])


def _evaluate(model: LSTMForecaster, loader: DataLoader, criterion: nn.Module) -> dict:
    model.eval()
    losses = []
    preds, targets = [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            outputs = model(batch_x).squeeze()
            loss = criterion(outputs, batch_y)
            losses.append(loss.item())
            preds.extend(outputs.cpu().numpy())
            targets.extend(batch_y.cpu().numpy())
    mae = mean_absolute_error(targets, preds)
    rmse = mean_squared_error(targets, preds, squared=False)
    r2 = r2_score(targets, preds)
    return {"loss": float(np.mean(losses)), "mae": float(mae), "rmse": float(rmse), "r2": float(r2)}


def train():
    X, y = _build_dataset()
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = _split_data(X, y)

    train_ds = TensorDataset(torch.tensor(x_train).unsqueeze(-1), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(x_val).unsqueeze(-1), torch.tensor(y_val))
    test_ds = TensorDataset(torch.tensor(x_test).unsqueeze(-1), torch.tensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=LSTM_CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=LSTM_CONFIG["batch_size"])
    test_loader = DataLoader(test_ds, batch_size=LSTM_CONFIG["batch_size"])

    model = LSTMForecaster().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_CONFIG["learning_rate"])

    best_val_mae = float("inf")
    history = []

    for epoch in range(LSTM_CONFIG["epochs"]):
        model.train()
        epoch_losses = []
        for batch_x, batch_y in tqdm(train_loader, desc=f"LSTM Epoch {epoch+1}/{LSTM_CONFIG['epochs']}", leave=False):
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_x).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        val_metrics = _evaluate(model, val_loader, criterion)
        history.append(val_metrics)
        LOGGER.info(
            "Epoch %d - train_loss=%.4f val_mae=%.4f val_rmse=%.4f r2=%.4f",
            epoch + 1,
            float(np.mean(epoch_losses)),
            val_metrics["mae"],
            val_metrics["rmse"],
            val_metrics["r2"],
        )
        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT_PATH)

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    test_metrics = _evaluate(model, test_loader, criterion)
    LOGGER.info("Test metrics: %s", test_metrics)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({"history": history, "test": test_metrics}, f, indent=2)

    return {"history": history, "test": test_metrics}


if __name__ == "__main__":
    train()

