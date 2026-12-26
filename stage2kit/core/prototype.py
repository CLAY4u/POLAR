"""Neighborhood Feature Statistics Calibration (NFSC), Eq.(11).

After each epoch NFSC performs a gradient-free pass over the training set in
evaluation mode, accumulates per-bin unprojected feature means, applies EMA
with momentum ``rho``, and linearly interpolates empty bins.  The resulting
snapshot supplies the next epoch's missing prototypes.

The accumulation is streaming (sum / count) so that a full MOSEI epoch never
has to be materialised in memory.
"""

from typing import Tuple

import torch
import torch.nn as nn


class PrototypeMemory(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_bins: int = 50,
        label_range: Tuple[float, float] = (-3.0, 3.0),
        momentum: float = 0.9,
        start_update: int = 0,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_bins = int(num_bins)
        self.label_min, self.label_max = float(label_range[0]), float(label_range[1])
        self.momentum = momentum
        self.start_update = int(start_update)

        self.register_buffer("running_mean", torch.zeros(num_bins, feature_dim))
        self.register_buffer("running_var", torch.ones(num_bins, feature_dim))
        self.register_buffer("running_mean_last_epoch", torch.zeros(num_bins, feature_dim))
        self.register_buffer("num_samples_tracked", torch.zeros(num_bins))

        self.register_buffer("_sum", torch.zeros(num_bins, feature_dim))
        self.register_buffer("_sumsq", torch.zeros(num_bins, feature_dim))
        self.register_buffer("_count", torch.zeros(num_bins))

    def bin_index(self, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.reshape(-1)
        idx = torch.floor(
            (labels - self.label_min) / (self.label_max - self.label_min) * self.num_bins
        ).long()
        return idx.clamp(0, self.num_bins - 1)

    @torch.no_grad()
    def begin_epoch(self):
        self._sum.zero_()
        self._sumsq.zero_()
        self._count.zero_()

    @torch.no_grad()
    def accumulate(self, features: torch.Tensor, labels: torch.Tensor):
        features = features.detach().float()
        idx = self.bin_index(labels.detach()).to(features.device)
        ones = torch.ones(idx.numel(), device=features.device)
        self._sum.index_add_(0, idx, features)
        self._sumsq.index_add_(0, idx, features * features)
        self._count.index_add_(0, idx, ones)

    @torch.no_grad()
    def finalize(self, epoch: int):
        """Compute the epoch statistics, EMA-update, interpolate empty bins."""
        device = self.running_mean.device
        count = self._count.to(device)
        observed = count > 0

        mean = self._sum.to(device) / count.clamp(min=1.0).unsqueeze(1)
        var = self._sumsq.to(device) / count.clamp(min=1.0).unsqueeze(1) - mean.pow(2)
        # Unbiased variance where possible; identical in spirit to torch.var.
        corr = count / (count - 1.0).clamp(min=1.0)
        var = (var * corr.unsqueeze(1)).clamp(min=0.0)

        if self.momentum is not None:
            factor = torch.full_like(count, float(self.momentum))
        else:
            factor = 1.0 - count / self.num_samples_tracked.clamp(min=1.0)

        if epoch <= self.start_update:
            factor = torch.zeros_like(factor)

        # EMA is applied only to bins observed in this epoch.
        for k in range(self.num_bins):
            if observed[k]:
                self.running_mean[k] = (1.0 - factor[k]) * mean[k] + factor[k] * self.running_mean[k]
                self.running_var[k] = (1.0 - factor[k]) * var[k] + factor[k] * self.running_var[k]
                self.num_samples_tracked[k] += count[k]

        # Linear interpolation for empty bins (cold-start guard).
        running = self.running_mean
        for k in range(self.num_bins):
            if not observed[k]:
                if k == 0:
                    running[0] = running[1]
                elif k == self.num_bins - 1:
                    running[-1] = running[-2]
                else:
                    running[k] = (running[k - 1] + running[k + 1]) / 2.0
        # Keep the variance table finite for empty bins as well.
        running_var = self.running_var
        for k in range(self.num_bins):
            if not observed[k]:
                if k == 0:
                    running_var[0] = running_var[1]
                elif k == self.num_bins - 1:
                    running_var[-1] = running_var[-2]
                else:
                    running_var[k] = (running_var[k - 1] + running_var[k + 1]) / 2.0

        self.running_mean_last_epoch = self.running_mean.clone()

    def last_epoch_mean(self) -> torch.Tensor:
        return self.running_mean_last_epoch

    @torch.no_grad()
    def reset(self):
        self.running_mean.zero_()
        self.running_var.fill_(1.0)
        self.running_mean_last_epoch.zero_()
        self.num_samples_tracked.zero_()
        self.begin_epoch()
