"""Adapter for ConFEDE-Graph (downstream fusion stage only).

ConFEDE's downstream ``TVA_fusion`` produces a concatenation of
modality-invariant (similar) and modality-specific (dissimilar) projections.
We split ``x1_all`` into those two halves and attach one training-only MLP
head per feature partition (Table A.7).  The contrastive pre-training stage is
left untouched, and all auxiliary heads are discarded before inference.
"""

from typing import Optional

import numpy as np
import torch

from ..core.view import Stage2View
from .base import BackboneAdapter
from .heads import MLPHead


class ConFEDEAdapter(BackboneAdapter):
    def __init__(self, backbone, encoder_fea_dim: int = 1024):
        super().__init__(backbone)
        self.uni_dim = int(encoder_fea_dim) // 2
        stream_dim = self.uni_dim * 3
        self.shared_head = MLPHead(stream_dim, 1, hidden_dim=max(stream_dim // 2, 1))
        self.specific_head = MLPHead(stream_dim, 1, hidden_dim=max(stream_dim // 2, 1))

    def _move(self, sample: dict) -> dict:
        out = {}
        for key, value in sample.items():
            if torch.is_tensor(value):
                out[key] = value.to(self.device)
            else:
                out[key] = value
        return out

    def forward_view(self, batch) -> Stage2View:
        sample = self._move(batch)
        labels = sample["regression_labels"].reshape(-1, 1)

        x1_all = self.backbone(sample, None, return_loss=False, return_emb=True)
        # ``TVA_fusion`` squeezes the batch dimension when B == 1.
        if x1_all.dim() == 1:
            x1_all = x1_all.reshape(1, -1)
        stream_dim = self.uni_dim * 3
        shared = x1_all[:, :stream_dim]
        specific = x1_all[:, stream_dim:]
        logits = self.backbone.TVA_decoder(x1_all)

        return Stage2View(
            logits=logits,
            fused=x1_all,
            shared=shared,
            aux_logits={
                "shared": self.shared_head(shared),
                "specific": self.specific_head(specific),
            },
            labels=labels,
        )

    def train_labels(self, dataloader) -> Optional[np.ndarray]:
        dataset = dataloader.dataset
        if hasattr(dataset, "data") and isinstance(dataset.data, dict):
            if "regression_labels" in dataset.data:
                return np.asarray(dataset.data["regression_labels"]).reshape(-1)
        return super().train_labels(dataloader)
