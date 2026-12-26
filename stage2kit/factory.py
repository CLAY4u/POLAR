"""Convenience builders for attaching Stage 2 to an arbitrary backbone."""

from typing import Optional

import torch

from .core.configs import get_preset
from .core.plugin import PluginConfig, Stage2Plugin
from .engine.trainer import Stage2Trainer


def build_plugin(
    adapter,
    train_loader,
    dataset: str,
    shared_dim: Optional[int] = None,
    overrides: Optional[dict] = None,
) -> Stage2Plugin:
    """Infer stream dimensions with one dry-run batch and build the plugin."""
    batch = next(iter(train_loader))
    with torch.no_grad():
        view = adapter.forward_view(batch)

    fused_dim = int(view.fused.size(1))
    if shared_dim is None and view.shared is not None:
        shared_dim = int(view.shared.size(1))

    values = get_preset(dataset)
    if overrides:
        values.update(overrides)
    cfg = PluginConfig.from_dict(values)

    train_labels = adapter.train_labels(train_loader)
    if train_labels is None:
        raise RuntimeError("Could not recover continuous training labels for PAC")

    return Stage2Plugin(
        fused_dim=fused_dim,
        shared_dim=shared_dim,
        config=cfg,
        train_labels=train_labels,
    )


def build_trainer(
    adapter,
    plugin,
    train_loader,
    valid_loader,
    test_loader,
    device,
    **kwargs,
) -> Stage2Trainer:
    return Stage2Trainer(
        adapter=adapter,
        plugin=plugin,
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        device=device,
        **kwargs,
    )
