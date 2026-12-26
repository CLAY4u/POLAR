"""Unified adaptation protocol for POLAR.

``protocol/`` owns the adapter contract, optimizer / LR policy, epoch budget,
validation-only selection rule, standard metrics and reporting.  The method
itself lives in :mod:`POLAR`.
"""

from .objective import Stage2Objective
from .registry import available_methods, build_objective, register
from .runner import run_cell
from .spec import (
    AdapterConfig,
    ProtocolConfig,
    TrainConfig,
    load_protocol,
)
from .trainer import ProtocolTrainer

__all__ = [
    "AdapterConfig",
    "ProtocolConfig",
    "TrainConfig",
    "Stage2Objective",
    "ProtocolTrainer",
    "available_methods",
    "build_objective",
    "load_protocol",
    "register",
    "run_cell",
]
