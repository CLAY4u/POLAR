"""Adapter for DMD (CVPR 2023)."""

import torch

from ..core.view import Stage2View
from .base import BackboneAdapter


class DMDAdapter(BackboneAdapter):
    def __init__(self, backbone, tap: str = "fused"):
        """``tap`` selects which representation Stage 2 regularises.

        * ``fused``    (default, historical): ``last_hs``, the concatenation of
          the gated modality reprs -- one residual block *before* the classifier.
        * ``prelogit``: ``last_hs_proj``, the tensor ``out_layer`` actually
          consumes.  Optional per-backbone engineering choice; default keeps
          every existing run bit-identical.
        """
        super().__init__(backbone)
        self.tap = tap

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
        fused = out["prelogit_features"] if self.tap == "prelogit" else out["fused_features"]
        return Stage2View(
            logits=out["output_logit"],
            fused=fused,
            shared=out["shared_features"],
            aux_logits={"shared": out.get("logits_c"), "specific": specific},
            labels=labels,
        )
