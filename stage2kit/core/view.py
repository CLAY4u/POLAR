"""Standardised data contract between a backbone and the Stage-2 plugin."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch


@dataclass
class Stage2View:
    """Everything Stage 2 needs from an arbitrary MSA backbone.

    Attributes
    ----------
    logits:
        Main prediction, shape ``[B, 1]``.  Required.
    fused:
        Fused multimodal feature, shape ``[B, D_f]``.  Required.
    shared:
        Optional modality-invariant / shared feature, shape ``[B, D_s]``.
        When a backbone has no such stream the adapter may either construct
        one (see ``SharedStreamEstimator``) or leave it as ``None``.
    aux_logits:
        Optional auxiliary predictions.  The keys understood by the plugin
        are ``"shared"`` (standard L1) and ``"specific"`` (PAC).
    labels:
        Ground-truth regression labels, shape ``[B, 1]`` or ``[B]``.
    meta:
        Free-form extras (sample ids, modality features, ...).
    """

    logits: torch.Tensor
    fused: torch.Tensor
    shared: Optional[torch.Tensor] = None
    aux_logits: Dict[str, torch.Tensor] = field(default_factory=dict)
    labels: Optional[torch.Tensor] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def as_tuple(self):
        return self.logits, self.fused, self.shared, self.aux_logits, self.labels
