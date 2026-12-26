"""Lightweight training-only heads and stream estimators for backbones lacking
a native shared / private readout (see Table A.7).

These modules are discarded before inference.
"""

import torch.nn as nn


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 1, hidden_dim: int = None, dropout: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or max(in_dim // 2, out_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class PlainHead(nn.Module):
    """``Linear -> ReLU -> Linear`` (no LayerNorm/dropout).

    Matches ``sklearn.neural_network.MLPClassifier`` exactly, so weights fitted
    by sklearn can be transplanted into the model for reproducible arbiter
    behaviour.
    """

    def __init__(self, in_dim: int, out_dim: int = 1, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class SharedStreamEstimator(nn.Module):
    """Project concatenated unimodal features into a modality-invariant stream."""

    def __init__(self, in_dim: int, shared_dim: int, hidden_dim: int = None, dropout: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or max(in_dim, shared_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, shared_dim),
        )

    def forward(self, x):
        return self.net(x)
