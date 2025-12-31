"""
Training script for the productivity classifier.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib.pyplot as plt

from ml.data.feature_engineering import ALL_CATEGORIES
from ml.models.classifier import ProductivityClassifier, DEVICE
from ml.training.hyperparameters import CLASSIFIER_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "labeled_sessions.csv"
CHECKPOINT_PATH = Path(__file__).resolve().parents[1] / "checkpoints" / "classifier_best.pth"
METRICS_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "classifier_metrics.json"
PLOT_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "plots" / "classifier_training.png"

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


def _normalize_column(values: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    return np.clip((values - min_val) / (max_val - min_val), 0.0, 1.0)


def _prepare_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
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
    labels = df["is_productive"].astype(np.float32).values
    return features, labels


def _split_data(features: np.ndarray, labels: np.ndarray):
    x_train, x_temp, y_train, y_temp = train_test_split(features, labels, test_size=0.2, random_state=SEED, stratify=labels)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def _evaluate(model: ProductivityClassifier, loader: DataLoader, criterion: nn.Module):
    model.eval()
    losses, preds, targets = [], [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            outputs = model(batch_x).squeeze()
            loss = criterion(outputs, batch_y)
            losses.append(loss.item())
            probs = outputs.detach().cpu().numpy()
            preds.extend((probs >= 0.5).astype(int).tolist())
            targets.extend(batch_y.cpu().numpy().astype(int).tolist())
    metrics = {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(targets, preds)),
        "precision": float(precision_score(targets, preds, zero_division=0)),
        "recall": float(recall_score(targets, preds, zero_division=0)),
        "f1": float(f1_score(targets, preds, zero_division=0)),
    }
    return metrics


def train(args) -> dict:
    df = pd.read_csv(DATA_PATH)
    features, labels = _prepare_features(df)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = _split_data(features, labels)

    train_ds = TensorDataset(torch.tensor(x_train), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(x_val), torch.tensor(y_val))
    test_ds = TensorDataset(torch.tensor(x_test), torch.tensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = ProductivityClassifier().to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []
        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)
        for batch_x, batch_y in progress:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_x).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        val_metrics = _evaluate(model, val_loader, criterion)
        avg_train_loss = float(np.mean(epoch_losses))
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        LOGGER.info(
            "Epoch %d - train_loss=%.4f val_loss=%.4f val_acc=%.4f val_f1=%.4f",
            epoch + 1,
            avg_train_loss,
            val_metrics["loss"],
            val_metrics["accuracy"],
            val_metrics["f1"],
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
            CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT_PATH)
        else:
            patience_counter += 1
            if patience_counter >= CLASSIFIER_CONFIG["early_stopping_patience"]:
                LOGGER.info("Early stopping triggered at epoch %d", epoch + 1)
                break

    # Load best and evaluate on test set
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    test_metrics = _evaluate(model, test_loader, criterion)
    LOGGER.info("Test metrics: %s", test_metrics)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "test": test_metrics,
        "val_history": history,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    _plot_history(history)
    return metrics_payload


def _plot_history(history: dict) -> None:
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax1 = plt.subplots()
    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_acc"], label="Val Accuracy", color="green")
    ax2.set_ylabel("Accuracy")
    fig.tight_layout()
    fig.savefig(PLOT_PATH)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Train productivity classifier.")
    parser.add_argument("--epochs", type=int, default=CLASSIFIER_CONFIG["epochs"])
    parser.add_argument("--lr", type=float, default=CLASSIFIER_CONFIG["learning_rate"])
    parser.add_argument("--batch-size", type=int, default=CLASSIFIER_CONFIG["batch_size"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)

