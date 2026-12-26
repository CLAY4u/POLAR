"""Generic CLI for running one POLAR adaptation cell.

A model entry script provides ``build(cfg) -> (adapter, loaders, meta)`` and a
config folder; this module owns argument parsing and the run loop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Optional

from .registry import available_methods, build_objective
from .runner import run_cell
from .spec import load_protocol
from .utils import apply_overrides, to_plain


def main(
    build_backbone: Callable,
    config_dir: str | Path,
    default_dataset: str = "mosi",
    argv: Optional[list[str]] = None,
) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="", help="explicit POLAR YAML/JSON cell")
    parser.add_argument("--dataset", default=default_dataset, help="mosi | mosei")
    parser.add_argument("--method", default="", help="registered objective name (default: polar)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default="", help="override output_dir")
    parser.add_argument("--override", action="append", default=[], help="dotted key=value")
    parser.add_argument("--list-methods", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build backbone + one batch + one forward/backward per method, then exit",
    )
    args = parser.parse_args(argv)

    if args.list_methods:
        print(json.dumps(available_methods(), indent=2))
        return 0

    if args.config:
        cfg = load_protocol(args.config)
    else:
        cfg = load_protocol(Path(config_dir) / f"{args.dataset}.yaml")
    if args.method:
        cfg.method = args.method
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.out:
        cfg.output_dir = args.out
    apply_overrides(cfg, args.override)

    print("POLAR cell:")
    print(json.dumps(to_plain(cfg), indent=2, ensure_ascii=False))

    adapter, loaders, _meta = build_backbone(cfg)

    if args.dry_run:
        names = [cfg.method] if args.method else available_methods()
        device = next(adapter.parameters()).device
        for name in names:
            objective = build_objective(name, adapter, loaders["train"], cfg).to(device)
            batch = next(iter(loaders["train"]))
            view = adapter.forward_view(batch)
            loss, logs = objective(view, epoch=1)
            loss.backward()
            print(f"DRY_RUN {name:18s} loss={float(loss):.6f} keys={sorted(logs)}")
            adapter.zero_grad(set_to_none=True)
            objective.zero_grad(set_to_none=True)
        print("DRY_RUN_OK")
        return 0

    objective = build_objective(cfg.method, adapter, loaders["train"], cfg)
    result = run_cell(cfg, adapter, objective, loaders)
    print("\nRESULT:")
    print(json.dumps(to_plain(result), indent=2, ensure_ascii=False))
    return 0
