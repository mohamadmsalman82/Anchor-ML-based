"""
PyTorch binary classifier for productivity prediction.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from ml.training.hyperparameters import CLASSIFIER_CONFIG

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ProductivityClassifier(nn.Module):
    """
    Productivity classifier neural network.

    Expected input shape: [batch_size, 8] with values in [0, 1].
    Output: Sigmoid probabilities in range [0, 1].
    """

    def __init__(self, input_dim: int = 8):
        super().__init__()
        widths = CLASSIFIER_CONFIG["architecture"]
        dropouts = CLASSIFIER_CONFIG["dropout_rates"]

        self.model = nn.Sequential(
            nn.Linear(input_dim, widths[0]),
            nn.ReLU(),
            nn.Dropout(dropouts[0]),
            nn.Linear(widths[0], widths[1]),
            nn.ReLU(),
            nn.Dropout(dropouts[1]),
            nn.Linear(widths[1], widths[2]),
            nn.ReLU(),
            nn.Dropout(dropouts[2]),
            nn.Linear(widths[2], 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning probabilities."""
        return self.model(x)

    @torch.no_grad()
    def predict(self, features) -> Tuple[int, float]:
        """
        Run inference on a single feature vector.

        Args:
            features: Iterable or tensor of shape [8].
        Returns:
            predicted_class (0/1), confidence score in [0,1].
        """
        self.eval()
        tensor = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        probs = self.forward(tensor).squeeze().detach()
        confidence = float(probs.item())
        predicted_class = int(confidence >= 0.5)
        return predicted_class, confidence

    def save_checkpoint(self, path: str) -> None:
        """Persist model weights to disk."""
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path: str, map_location: str | torch.device | None = None) -> None:
        """Load model weights from disk."""
        self.load_state_dict(torch.load(path, map_location=map_location or DEVICE))

