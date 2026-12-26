"""Adapter for MISA (ACL 2020).

MISA already exposes shared and private vectors.  We read them after the
forward pass and attach training-only shared/specific auxiliary MLP heads
(Table A.7); all added heads are discarded before inference.
"""

from typing import Optional

import numpy as np
import torch

from ..core.view import Stage2View
from .base import BackboneAdapter
from .heads import MLPHead


class MISAAdapter(BackboneAdapter):
    def __init__(self, backbone, hidden_size: int):
        super().__init__(backbone)
        self.hidden_size = int(hidden_size)
        dim = self.hidden_size * 3
        self.shared_head = MLPHead(dim, 1, hidden_dim=max(dim // 2, 1))
        self.specific_head = MLPHead(dim, 1, hidden_dim=max(dim // 2, 1))

    def forward_view(self, batch) -> Stage2View:
        sentences, visual, acoustic, labels, lengths, b_sent, b_type, b_mask = batch
        device = self.device
        sentences = sentences.to(device)
        visual = visual.to(device)
        acoustic = acoustic.to(device)
        b_sent = b_sent.to(device)
        b_type = b_type.to(device)
        b_mask = b_mask.to(device)
        lengths = lengths.cpu()
        labels = labels.to(device).reshape(-1, 1)

        logits = self.backbone(sentences, visual, acoustic, lengths, b_sent, b_type, b_mask)

        private = torch.cat(
            [self.backbone.utt_private_t, self.backbone.utt_private_v, self.backbone.utt_private_a],
            dim=-1,
        )
        shared = torch.cat(
            [self.backbone.utt_shared_t, self.backbone.utt_shared_v, self.backbone.utt_shared_a],
            dim=-1,
        )
        fused = torch.cat([private, shared], dim=-1)
        return Stage2View(
            logits=logits,
            fused=fused,
            shared=shared,
            aux_logits={
                "shared": self.shared_head(shared),
                "specific": self.specific_head(private),
            },
            labels=labels,
            meta={"private": private},
        )

    def train_labels(self, dataloader) -> Optional[np.ndarray]:
        dataset = dataloader.dataset
        if hasattr(dataset, "data"):
            values = []
            for sample in dataset.data:
                values.append(float(np.asarray(sample[1]).reshape(-1)[0]))
            return np.asarray(values, dtype=np.float32)
        return super().train_labels(dataloader)
