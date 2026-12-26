"""POLAR: training-only polarity-aware ordinal adaptation for MSA regressors.

The package contains:
  * ``core``      PAC (label space) + S-GOMR/NFSC (feature space);
  * ``adapters``  backbone-specific feature/head extraction;
  * ``engine``    a generic trainer with validation-based early stopping.

All adaptation modules are discarded before inference, leaving the backbone
architecture and inference cost unchanged.
"""

from .core import (
    PluginConfig,
    Stage2Plugin,
    Stage2View,
    get_preset,
)
from .engine import Stage2Trainer, compute_metrics
from .factory import build_plugin, build_trainer

__all__ = [
    "Stage2View",
    "PluginConfig",
    "Stage2Plugin",
    "Stage2Trainer",
    "compute_metrics",
    "get_preset",
    "build_plugin",
    "build_trainer",
]
