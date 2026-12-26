"""Generic objective registry for the adaptation protocol."""

from __future__ import annotations

from typing import Callable, Dict, List

from .objective import Stage2Objective
from .spec import ProtocolConfig

Builder = Callable[..., Stage2Objective]

_BUILDERS: Dict[str, Builder] = {}
_ALIASES: Dict[str, str] = {}


def register(name: str, builder: Builder, aliases: List[str] | None = None) -> None:
    key = name.strip().lower()
    _BUILDERS[key] = builder
    for alias in aliases or []:
        _ALIASES[alias.strip().lower()] = key


def resolve(name: str) -> str:
    key = name.strip().lower()
    return _ALIASES.get(key, key)


def build_objective(name: str, adapter, train_loader, cfg: ProtocolConfig) -> Stage2Objective:
    key = resolve(name)
    if key not in _BUILDERS:
        raise KeyError(
            f"unknown objective {name!r}; registered: {sorted(_BUILDERS)}. "
            "Register it with protocol.register() first."
        )
    return _BUILDERS[key](adapter, train_loader, cfg)


def available_methods() -> List[str]:
    return sorted(_BUILDERS)
