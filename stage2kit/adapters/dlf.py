"""Adapter for DLF."""

import torch

from ..core.view import Stage2View
from .base import BackboneAdapter


class DLFAdapter(BackboneAdapter):
    def forward_view(self, batch) -> Stage2View:
        device = self.device
        text = batch["text"].to(device)
        audio = batch["audio"].to(device)
        vision = batch["vision"].to(device)
        labels = batch["labels"]["M"].to(device).reshape(-1, 1)

        out = self.backbone(text, audio, vision)
        specific = (
            out["logits_l_hetero"] + out["logits_v_hetero"] + out["logits_a_hetero"]
        ) / 3.0
        return Stage2View(
            logits=out["output_logit"],
            fused=out["fused_features"],
            shared=out["shared_features"],
            aux_logits={"shared": out.get("logits_c"), "specific": specific},
            labels=labels,
        )
