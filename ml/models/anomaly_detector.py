"""
Autoencoder for behavioral anomaly detection.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F

from ml.training.hyperparameters import ANOMALY_CONFIG

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AnomalyDetector(nn.Module):
    """
    Autoencoder modeling normal session behavior.

    Input shape: [batch, 6] (behavioral features scaled to [0, 1]).
    Output shape: [batch, 6] reconstruction.
    """

    def __init__(self, input_dim: int = 6):
        super().__init__()
        enc_dims = ANOMALY_CONFIG["encoder_dims"]
        dec_dims = ANOMALY_CONFIG["decoder_dims"]
        dropout = ANOMALY_CONFIG["dropout"]

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, enc_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(enc_dims[1], enc_dims[2]),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(dec_dims[0], dec_dims[1]),
            nn.ReLU(),
            nn.Linear(dec_dims[1], dec_dims[2]),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        return self.decoder(latent)

    @torch.no_grad()
    def get_anomaly_score(self, features: Iterable[float]) -> float:
        """Return reconstruction error for a single feature vector."""
        tensor = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        recon = self.forward(tensor)
        mse = F.mse_loss(recon, tensor, reduction="none").mean(dim=1)
        return float(mse.item())

    @torch.no_grad()
    def is_anomaly(self, features: Iterable[float], threshold: float) -> bool:
        """Decide whether the sample is anomalous given a threshold."""
        return self.get_anomaly_score(features) > threshold

    def save_checkpoint(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path: str, map_location: str | torch.device | None = None) -> None:
        self.load_state_dict(torch.load(path, map_location=map_location or DEVICE))

