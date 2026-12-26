"""POLAR training-only plugin: label-space PAC + feature-space S-GOMR + NFSC.

The plugin owns every training-time module and buffer (MBP projectors and NFSC
prototype memories) but no inference-time module.  Attach it to an adapter
exposing a :class:`Stage2View`; at test time all plugin modules are discarded,
yielding exact inference equivalence with the adapted backbone.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mbp import ManifoldBottleneckProjector
from .pac import PACLoss
from .prototype import PrototypeMemory
from .sgomr import sgomr_loss
from .view import Stage2View


@dataclass
class PluginConfig:
    proj_dim: int = 128
    num_bins: int = 50
    label_range: Tuple[float, float] = (-3.0, 3.0)

    pac_bins: int = 30
    pac_sigma: float = 1.5
    pac_gamma: float = 0.5
    polarity_margin: float = 0.3
    polarity_weight: float = 4.0

    w_main: float = 1.0
    w_shared_logit: float = 1.0
    w_specific: float = 2.0

    sgomr_enabled: bool = True
    sgomr_warmup_epochs: int = 0
    w_con: float = 0.006
    w_uni: float = 0.0001
    w_smo: float = 0.005
    w_ord: float = 0.005
    temperature: float = 0.01
    num_ref_points: int = 1000
    smo_alpha: float = 0.3
    smo_beta: float = 0.1

    nfsc_momentum: Optional[float] = 0.9
    nfsc_start_update: int = 0
    surrogate_in_projected_space: bool = False

    streams: Sequence[str] = ("fused", "shared")

    @classmethod
    def from_dict(cls, values: dict) -> "PluginConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in values.items() if k in known})


class Stage2Plugin(nn.Module):
    def __init__(
        self,
        fused_dim: int,
        shared_dim: Optional[int] = None,
        config: Optional[PluginConfig] = None,
        train_labels: Optional[Sequence[float]] = None,
        reference_seed: int = 2024,
    ):
        super().__init__()
        self.cfg = config or PluginConfig()

        dims = {"fused": int(fused_dim), "shared": None if shared_dim is None else int(shared_dim)}
        self.stream_dims = {k: v for k, v in dims.items() if v is not None}

        # PAC is parameter-free; it only needs the training label histogram.
        self.pac = None
        if train_labels is not None:
            self.pac = PACLoss(
                train_labels,
                bins=self.cfg.pac_bins,
                sigma=self.cfg.pac_sigma,
                gamma=self.cfg.pac_gamma,
                polarity_margin=self.cfg.polarity_margin,
                polarity_weight=self.cfg.polarity_weight,
                label_range=self.cfg.label_range,
            )

        self.mbp = nn.ModuleDict()
        self.prototypes = nn.ModuleDict()
        for name, dim in self.stream_dims.items():
            if name not in self.cfg.streams:
                continue
            self.mbp[name] = ManifoldBottleneckProjector(dim, self.cfg.proj_dim)
            proto_dim = self.cfg.proj_dim if self.cfg.surrogate_in_projected_space else dim
            self.prototypes[name] = PrototypeMemory(
                feature_dim=proto_dim,
                num_bins=self.cfg.num_bins,
                label_range=self.cfg.label_range,
                momentum=self.cfg.nfsc_momentum,
                start_update=self.cfg.nfsc_start_update,
            )

        generator = torch.Generator().manual_seed(reference_seed)
        points = torch.randn(self.cfg.num_ref_points, self.cfg.proj_dim, generator=generator)
        points = F.normalize(points, dim=1)
        self.register_buffer("reference_points", points)

    # ------------------------------------------------------------------
    # losses
    # ------------------------------------------------------------------
    def loss(
        self,
        view: Stage2View,
        labels: Optional[torch.Tensor] = None,
        epoch: int = 1,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        labels = view.labels if labels is None else labels
        if labels is None:
            raise ValueError("Stage2View.labels is required")
        labels = labels.reshape(-1, 1).float()

        total = view.logits.new_zeros(())
        logs: Dict[str, float] = {}

        # ---- Label-space calibration, Eq.(5) ----
        if self.pac is not None and self.cfg.w_main != 0.0:
            pac_main = self.pac(view.logits, labels)
            total = total + self.cfg.w_main * pac_main
            logs["pac_main"] = float(pac_main.detach())

        shared_logits = view.aux_logits.get("shared")
        if shared_logits is not None and self.cfg.w_shared_logit != 0.0:
            shared_l1 = F.l1_loss(shared_logits.reshape(-1, 1), labels)
            total = total + self.cfg.w_shared_logit * shared_l1
            logs["l1_shared"] = float(shared_l1.detach())

        specific_logits = view.aux_logits.get("specific")
        if specific_logits is not None and self.pac is not None and self.cfg.w_specific != 0.0:
            pac_specific = self.pac(specific_logits, labels)
            total = total + self.cfg.w_specific * pac_specific
            logs["pac_specific"] = float(pac_specific.detach())

        # ---- Feature-space manifold regularization, Eq.(12) ----
        if self.cfg.sgomr_enabled and epoch >= self.cfg.sgomr_warmup_epochs:
            for name in self.cfg.streams:
                if name not in self.mbp:
                    continue
                features = getattr(view, name, None)
                if features is None:
                    continue
                terms = sgomr_loss(
                    features=features,
                    labels=labels,
                    projector=self.mbp[name],
                    prototype_mean=self.prototypes[name].last_epoch_mean(),
                    reference_points=self.reference_points,
                    num_bins=self.cfg.num_bins,
                    label_range=self.cfg.label_range,
                    temperature=self.cfg.temperature,
                    smo_alpha=self.cfg.smo_alpha,
                    smo_beta=self.cfg.smo_beta,
                    surrogate_in_projected_space=self.cfg.surrogate_in_projected_space,
                )
                stream_loss = (
                    self.cfg.w_con * terms["con"]
                    + self.cfg.w_uni * terms["uni"]
                    + self.cfg.w_smo * terms["smo"]
                    + self.cfg.w_ord * terms["ord"]
                )
                total = total + stream_loss
                for key in ("con", "uni", "smo", "ord"):
                    logs[f"{name}_{key}"] = float(terms[key].detach())
                logs[f"{name}_empty"] = float(terms["num_empty"])
                logs[f"{name}_sgomr"] = float(stream_loss.detach())

        logs["total"] = float(total.detach())
        return total, logs

    # ------------------------------------------------------------------
    # NFSC refresh (end of epoch)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def refresh(self, adapter, dataloader, epoch: int) -> Dict[str, int]:
        for name in self.mbp:
            self.prototypes[name].begin_epoch()

        for batch in dataloader:
            view = adapter.forward_view(batch)
            labels = view.labels
            if labels is None:
                continue
            for name in self.mbp:
                features = getattr(view, name, None)
                if features is None:
                    continue
                if self.cfg.surrogate_in_projected_space:
                    features = self.mbp[name](features)
                self.prototypes[name].accumulate(features, labels)

        counts = {}
        for name in self.mbp:
            self.prototypes[name].finalize(epoch)
            counts[name] = int(self.prototypes[name]._count.sum().item())
        return counts

    def describe(self) -> str:
        return (
            f"Stage2Plugin(streams={list(self.stream_dims)}, proj_dim={self.cfg.proj_dim}, "
            f"bins={self.cfg.num_bins}, pac_bins={self.cfg.pac_bins}, "
            f"gamma={self.cfg.pac_gamma}, lambda={self.cfg.polarity_weight})"
        )
