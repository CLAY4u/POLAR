"""Small utilities shared by the protocol package."""

from __future__ import annotations

import contextlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import numpy as np


def project_root() -> Path:
    """``/home/clay/project/migration`` when this file lives in ``protocol/``."""
    return Path(__file__).resolve().parents[1]


def ensure_project_root_on_path() -> Path:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


@contextlib.contextmanager
def pushd(path: os.PathLike | str) -> Iterator[Path]:
    old = Path.cwd()
    p = Path(path)
    os.chdir(p)
    try:
        yield p
    finally:
        os.chdir(old)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_scalar(value: str) -> Any:
    """Parse ``5e-5`` / ``true`` / ``[1,2]`` / ``{"a":1}`` from a CLI override."""
    text = value.strip()
    try:
        return json.loads(text)
    except Exception:
        return value


def apply_overrides(obj: Any, pairs: Optional[list[str]]) -> Any:
    """Apply ``a.b.c=value`` pairs to a dataclass tree."""
    if not pairs:
        return obj
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"override must be key=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        parts = key.split(".")
        target = obj
        for part in parts[:-1]:
            if isinstance(target, dict):
                if part not in target:
                    target[part] = {}
                target = target[part]
            else:
                if not hasattr(target, part):
                    raise AttributeError(f"unknown config key: {key}")
                target = getattr(target, part)
        leaf = parts[-1]
        value = parse_scalar(raw)
        if isinstance(target, dict):
            target[leaf] = value
        else:
            if not hasattr(target, leaf):
                raise AttributeError(f"unknown config key: {key}")
            setattr(target, leaf, value)
    return obj


def to_plain(obj: Any) -> Any:
    """Best-effort conversion of dataclasses / numpy / torch scalars to JSON."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_plain(v) for k, v in obj.__dict__.items()}
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def write_json(path: os.PathLike | str, payload: Dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(to_plain(payload), fh, indent=2, ensure_ascii=False)
    return p
