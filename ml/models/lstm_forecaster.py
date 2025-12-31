"""
LSTM forecaster predicting next-day productivity from 7-day history.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from ml.training.hyperparameters import LSTM_CONFIG

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LSTMForecaster(nn.Module):
    """
    Two-layer LSTM for regression.

    Input shape: [batch, seq_len, 1]
    Output shape: [batch, 1] with values in [0, 1].
    """

    def __init__(self):
        super().__init__()
        self.hidden_size = LSTM_CONFIG["hidden_size"]
        self.num_layers = LSTM_CONFIG["num_layers"]
        self.dropout = LSTM_CONFIG["dropout"]

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(self.hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last_hidden = output[:, -1, :]
        return self.fc(last_hidden)

    @torch.no_grad()
    def predict_next_day(self, history_7days: Iterable[float]) -> float:
        """Predict the next day's productivity score given <=7 history values."""
        seq = list(history_7days)
        if len(seq) < LSTM_CONFIG["sequence_length"]:
            pad_value = seq[-1] if seq else 0.5
            pad_len = LSTM_CONFIG["sequence_length"] - len(seq)
            seq = [pad_value] * pad_len + seq
        elif len(seq) > LSTM_CONFIG["sequence_length"]:
            seq = seq[-LSTM_CONFIG["sequence_length"] :]
        tensor = torch.tensor(seq, dtype=torch.float32, device=DEVICE).view(1, -1, 1)
        self.eval()
        pred = self.forward(tensor).squeeze().item()
        return float(pred)

    def save_checkpoint(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path: str, map_location: str | torch.device | None = None) -> None:
        self.load_state_dict(torch.load(path, map_location=map_location or DEVICE))

