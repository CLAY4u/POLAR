"""Adapter for Self-MM (AAAI 2021).

Self-MM has a fused representation but no shared/private split and no
private prediction head.  We add (Table A.7):

* a ``SharedStreamEstimator`` that maps the concatenated unimodal features to
  a modality-invariant stream (training-time only);
* a shared auxiliary head (standard L1) and a private auxiliary head (PAC).

All added modules live in the adapter and are discarded at inference.
"""

import torch

from ..core.view import Stage2View
from .base import BackboneAdapter
from .heads import MLPHead, SharedStreamEstimator


class SelfMMAdapter(BackboneAdapter):
    def __init__(self, backbone, args):
        super().__init__(backbone)
        modality_dim = int(args.post_text_dim + args.post_audio_dim + args.post_video_dim)
        shared_dim = int(args.post_fusion_dim)
        self.modality_dim = modality_dim
        self.shared_dim = shared_dim

        self.shared_estimator = SharedStreamEstimator(modality_dim, shared_dim)
        self.shared_head = MLPHead(shared_dim, 1, hidden_dim=max(shared_dim // 2, 1))
        self.specific_head = MLPHead(modality_dim, 1, hidden_dim=max(modality_dim // 2, 1))

    def _modal(self, value):
        if isinstance(value, (tuple, list)):
            x, lengths = value
            return x.to(self.device), lengths
        return value.to(self.device), None

    def forward_view(self, batch) -> Stage2View:
        text = batch["text"].to(self.device)
        audio, audio_len = self._modal(batch["audio"])
        video_key = "video" if "video" in batch else "vision"
        video, video_len = self._modal(batch[video_key])
        labels = batch["labels"]["M"].to(self.device).reshape(-1, 1)

        if audio_len is None:
            audio_len = batch.get("audio_lengths")
        if video_len is None:
            video_len = batch.get("vision_lengths")
        if audio_len is None:
            audio_len = torch.full((audio.size(0),), audio.size(1), dtype=torch.long)
        if video_len is None:
            video_len = torch.full((video.size(0),), video.size(1), dtype=torch.long)

        out = self.backbone(text, (audio, audio_len.cpu()), (video, video_len.cpu()))

        modality = torch.cat(
            [out["Feature_t"], out["Feature_a"], out["Feature_v"]], dim=-1
        )
        shared = self.shared_estimator(modality)
        return Stage2View(
            logits=out["M"],
            fused=out["Feature_f"],
            shared=shared,
            aux_logits={
                "shared": self.shared_head(shared),
                "specific": self.specific_head(modality),
            },
            labels=labels,
            meta={"modality": modality},
        )
