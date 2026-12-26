"""Polarity-Aware Calibration (PAC), Eq.(2)-(4) of the POLAR paper.

Two components:
  1. Label Distribution Smoothing (LDS) density re-weighting (Yang et al.).
  2. A soft-margin sign-reversal penalty that only fires for samples with an
     unambiguous annotated polarity, ``|y| > delta_m``.

The loss is parameter-free; only the pre-computed LDS table is stored as a
buffer, so it can be attached to any regression head.
"""

from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d


class PACLoss(nn.Module):
    r"""``L_PAC(y_hat, y) = (1/N) sum_i (w_{b(y_i)} + lambda f_i) |y_hat_i - y_i|``.

    Parameters
    ----------
    train_labels:
        Continuous training labels used to estimate the LDS histogram.
    bins:
        Number of PAC bins ``J = B`` (paper: 30).
    sigma:
        Gaussian smoothing kernel width of the LDS histogram (paper: 1.5 bins).
    gamma:
        Inverse-density exponent (paper: 0.5 on MOSI, 1.0 on MOSEI).
    polarity_margin:
        Neutral-band half-width ``delta_m`` (paper: 0.3).
    polarity_weight:
        Polarity flip penalty ``lambda`` (paper: 4.0 on MOSI, 2.0 on MOSEI).
    label_range:
        Continuous label interval, always ``(-3.0, 3.0)`` for MOSI/MOSEI.
    """

    def __init__(
        self,
        train_labels: Sequence[float],
        bins: int = 30,
        sigma: float = 1.5,
        gamma: float = 0.5,
        polarity_margin: float = 0.3,
        polarity_weight: float = 4.0,
        label_range: Tuple[float, float] = (-3.0, 3.0),
    ):
        super().__init__()
        self.bins = int(bins)
        self.gamma = float(gamma)
        self.polarity_margin = float(polarity_margin)
        self.polarity_weight = float(polarity_weight)
        self.label_min, self.label_max = float(label_range[0]), float(label_range[1])

        labels = np.asarray(train_labels, dtype=np.float64).reshape(-1)
        counts, edges = np.histogram(labels, bins=self.bins, range=(self.label_min, self.label_max))
        counts = counts.astype(np.float64)

        # Eq.(2)/(3): empirical histogram -> Gaussian-smoothed density -> inverse power.
        smoothed = gaussian_filter1d(counts, sigma=float(sigma))
        smoothed = np.maximum(smoothed, 1e-8)
        weights = smoothed ** (-self.gamma)
        # (1/B) sum_b w_b = 1, i.e. the mean LDS weight is 1.
        weights = weights * (self.bins / weights.sum())

        self.register_buffer("lds_weights", torch.from_numpy(weights).float())
        self.register_buffer("bin_edges", torch.from_numpy(edges.astype(np.float64)).float())

        self._flip_count = 0
        self._total_count = 0

    def bin_index(self, labels: torch.Tensor) -> torch.Tensor:
        """Eq.(2): boundary-clipped uniform quantisation."""
        labels = labels.reshape(-1)
        idx = torch.floor(
            (labels - self.label_min) / (self.label_max - self.label_min) * self.bins
        ).long()
        return idx.clamp(0, self.bins - 1)

    def forward(self, pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        pred = pred.reshape(-1, 1).float()
        labels = labels.reshape(-1, 1).float()

        idx = self.bin_index(labels)
        sample_weights = self.lds_weights.to(pred.device)[idx].unsqueeze(1)

        abs_err = torch.abs(pred - labels)
        weighted_l1 = sample_weights * abs_err

        # Eq.(3): soft-margin polarity-flip indicator.
        flip_mask = (torch.sign(pred) != torch.sign(labels)) & (
            torch.abs(labels) > self.polarity_margin
        )
        flip_penalty = self.polarity_weight * abs_err * flip_mask.float()

        with torch.no_grad():
            self._flip_count = int(flip_mask.sum().item())
            self._total_count = int(labels.numel())

        return (weighted_l1 + flip_penalty).mean()

    def get_stats(self) -> dict:
        return {
            "flip_ratio": self._flip_count / max(self._total_count, 1),
            "flip_count": self._flip_count,
            "total_count": self._total_count,
        }
