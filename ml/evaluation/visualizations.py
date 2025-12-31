"""
Visualization helpers for Anchor ML models.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PLOT_DIR = Path(__file__).resolve().parent / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path) -> dict | None:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def plot_classifier_curves():
    metrics = _load_json(Path(__file__).resolve().parents[1] / "evaluation" / "classifier_metrics.json")
    if not metrics:
        return
    history = metrics.get("val_history", {})
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    plt.figure()
    plt.plot(epochs, history.get("train_loss", []), label="Train Loss")
    plt.plot(epochs, history.get("val_loss", []), label="Val Loss")
    plt.plot(epochs, history.get("val_acc", []), label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.title("Classifier Training Curves")
    plt.savefig(PLOT_DIR / "classifier_training_curves.png")
    plt.close()

    cm = np.array(metrics.get("test", {}).get("confusion_matrix", [[0, 0], [0, 0]]))
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(PLOT_DIR / "classifier_confusion_matrix.png")
    plt.close()


def plot_lstm_predictions():
    metrics = _load_json(Path(__file__).resolve().parents[1] / "evaluation" / "lstm_metrics.json")
    if not metrics:
        return
    history = metrics.get("history", [])
    maes = [h.get("mae") for h in history]
    plt.figure()
    plt.plot(range(1, len(maes) + 1), maes)
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.title("LSTM Validation MAE")
    plt.savefig(PLOT_DIR / "lstm_mae.png")
    plt.close()


def plot_anomaly_distribution():
    metrics = _load_json(Path(__file__).resolve().parents[1] / "evaluation" / "anomaly_metrics.json")
    if not metrics:
        return
    # Placeholder distribution plot using threshold
    threshold = metrics.get("threshold", 0.05)
    plt.figure()
    sns.kdeplot([threshold * 0.5, threshold, threshold * 1.5])
    plt.axvline(threshold, color="red", linestyle="--", label="Threshold")
    plt.legend()
    plt.title("Anomaly Score Distribution (illustrative)")
    plt.savefig(PLOT_DIR / "anomaly_scores.png")
    plt.close()


def plot_feature_importance():
    # Placeholder gradient-based importance vector
    importance = np.array([0.2, 0.15, 0.1, 0.18, 0.12, 0.25])
    labels = [
        "session_duration",
        "tab_switch_rate",
        "idle_rate",
        "domain_diversity",
        "avg_segment_duration",
        "time_of_day_var",
    ]
    plt.figure(figsize=(8, 4))
    sns.barplot(x=importance, y=labels, orient="h")
    plt.title("Feature Importance (placeholder)")
    plt.savefig(PLOT_DIR / "feature_importance.png")
    plt.close()


def main():
    plot_classifier_curves()
    plot_lstm_predictions()
    plot_anomaly_distribution()
    plot_feature_importance()


if __name__ == "__main__":
    main()

