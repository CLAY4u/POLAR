"""Configuration for the unified POLAR adaptation protocol.

A cell is ``(backbone, dataset)``.  Every method in the same cell shares these
training settings; only ``method_params`` (the POLAR hyper-parameters) varies.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

from .utils import to_plain


@dataclass
class TrainConfig:
    batch_size: Optional[int] = None
    epochs: int = 15
    early_stop: int = 8
    patience: int = 5
    grad_clip: float = 1.0
    update_epochs: int = 1
    lr: float = 5e-5
    lr_head: float = 0.0
    freeze_backbone: bool = False
    optimizer: str = "adam"
    scheduler: str = "plateau"
    #: Validation metric used for checkpoint selection and early stopping
    #: (MAE is the primary criterion in the paper).
    key_eval: str = "MAE"
    save_every_epoch: bool = False
    #: Keep ``best_valid.pth`` / ``epoch_*.pth`` for debugging.
    keep_intermediate_weights: bool = False


@dataclass
class AdapterConfig:
    name: str = "dlf"
    stage1_ckpt: str = ""
    tap: str = "fused"
    config_file: str = ""
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProtocolConfig:
    protocol: str = "POLAR-v1"
    backbone: str = "dlf"
    dataset: str = "mosi"
    seed: int = 1111
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    method: str = "polar"
    method_params: Dict[str, Any] = field(default_factory=dict)
    output_dir: str = "experiments/protocol_runs"
    notes: str = ""

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "ProtocolConfig":
        values = dict(values or {})
        adapter = AdapterConfig(**values.pop("adapter", {}) or {})
        train = TrainConfig(**values.pop("train", {}) or {})
        known = {f.name for f in fields(cls)}
        core = {k: v for k, v in values.items() if k in known and k not in {"adapter", "train"}}
        return cls(adapter=adapter, train=train, **core)

    def to_dict(self) -> Dict[str, Any]:
        return to_plain(self)


def _load_raw(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    with open(path, "r", encoding="utf-8") as fh:
        if suffix in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "PyYAML is required for YAML protocol files; use JSON or install pyyaml"
                ) from exc
            return yaml.safe_load(fh) or {}
        return json.load(fh)


def load_protocol(path: str | Path) -> ProtocolConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return ProtocolConfig.from_dict(_load_raw(p))
