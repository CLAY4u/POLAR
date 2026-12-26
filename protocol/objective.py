"""The method slot in the unified POLAR adaptation protocol.

The protocol owns the adapter, optimizer, epoch budget, validation-based
selection rule, metrics and reporting; the objective owns the loss and any
training-time modules (and the end-of-epoch NFSC refresh).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from POLAR.core.view import Stage2View


class Stage2Objective(nn.Module):
    """Base class for a Stage-2 adaptation objective."""

    def prepare(self, adapter, train_loader) -> None:
        """One-off preparation (label priors, bins, caches)."""

    def forward(self, view: Stage2View, epoch: int = 1) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Return ``(loss, logs)``.  ``loss`` must be differentiable w.r.t. ``view``."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, view: Stage2View) -> torch.Tensor:
        """Prediction used for evaluation.  Default: the backbone's own logits."""
        return view.logits

    def on_epoch_end(self, adapter, train_loader, epoch: int) -> None:
        """Optional end-of-epoch hook (e.g. NFSC prototype refresh)."""

    def describe(self) -> str:
        return self.__class__.__name__
