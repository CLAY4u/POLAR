"""Base class for backbone adapters."""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ..core.view import Stage2View


class BackboneAdapter(nn.Module):
    """Wrap a backbone and expose a :class:`Stage2View`.

    Subclasses only need to implement :meth:`forward_view` and, when the
    native batch layout differs, :meth:`train_labels`.
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    @property
    def device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def forward_view(self, batch) -> Stage2View:  # pragma: no cover - interface
        raise NotImplementedError

    # ------------------------------------------------------------------
    def load_backbone_state_dict(self, path: str, strict: bool = True, map_location="cpu"):
        state = torch.load(path, map_location=map_location)
        if isinstance(state, dict):
            for key in ("state_dict", "model", "adapter"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
        if isinstance(state, dict):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.backbone.load_state_dict(state, strict=strict)

    def backbone_state_dict(self):
        return self.backbone.state_dict()

    # ------------------------------------------------------------------
    @staticmethod
    def _labels_from_dataset(dataset) -> Optional[np.ndarray]:
        if hasattr(dataset, "labels") and isinstance(dataset.labels, dict):
            if "M" in dataset.labels:
                return np.asarray(dataset.labels["M"]).reshape(-1)
        if hasattr(dataset, "data") and isinstance(dataset.data, dict):
            if "regression_labels" in dataset.data:
                return np.asarray(dataset.data["regression_labels"]).reshape(-1)
        return None

    def train_labels(self, dataloader) -> Optional[np.ndarray]:
        labels = self._labels_from_dataset(dataloader.dataset)
        if labels is not None:
            return labels
        # Generic fallback: one pass over the loader.
        collected = []
        with torch.no_grad():
            for batch in dataloader:
                view = self.forward_view(batch)
                if view.labels is not None:
                    collected.append(view.labels.detach().cpu().reshape(-1).numpy())
        return np.concatenate(collected) if collected else None
