"""Run one protocol cell, keep the selected weights, record the result."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from .report import record_result
from .spec import ProtocolConfig
from .trainer import ProtocolTrainer
from .utils import set_seed, write_json


def _device(adapter) -> torch.device:
    try:
        return next(adapter.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _cleanup_weights(run_dir: Path, keep_intermediate: bool) -> List[Dict[str, Any]]:
    """Remove intermediate checkpoints; keep only the selected ``best.pth``.

    If ``best.pth`` is missing, keep ``best_valid.pth`` as the fallback.  The
    final result.json / summary.csv record exactly what was kept and removed.
    """
    if keep_intermediate:
        return []

    best = run_dir / "best.pth"
    fallback = run_dir / "best_valid.pth"
    keep = {"best.pth"}
    if not best.is_file() and fallback.is_file():
        keep.add("best_valid.pth")

    removed: List[Dict[str, Any]] = []
    for pattern in ("epoch_*.pth", "best_valid.pth"):
        for path in sorted(run_dir.glob(pattern)):
            if path.name in keep:
                continue
            try:
                size = path.stat().st_size
                path.unlink()
                removed.append({"file": path.name, "bytes": int(size)})
            except OSError as exc:  # do not fail an otherwise valid run
                removed.append({"file": path.name, "error": str(exc)})
    return removed


def run_cell(
    cfg: ProtocolConfig,
    adapter,
    objective,
    loaders: Dict[str, Any],
    device: Optional[torch.device] = None,
    checkpoint_dir: Optional[str] = None,
    logger=None,
) -> Dict[str, Any]:
    """Run the protocol for one (backbone, dataset, method, seed) cell."""
    device = device or _device(adapter)
    set_seed(cfg.seed)
    started = time.time()
    started_at = datetime.now().isoformat(timespec="seconds")
    run_dir = Path(checkpoint_dir or Path(cfg.output_dir) / f"{cfg.backbone}_{cfg.dataset}_{cfg.method}_s{cfg.seed}")
    trainer = ProtocolTrainer(
        adapter=adapter,
        objective=objective,
        train_loader=loaders["train"],
        valid_loader=loaders["valid"],
        test_loader=loaders["test"],
        device=device,
        cfg=cfg,
        checkpoint_dir=str(run_dir),
        logger=logger,
    )

    baseline = trainer.evaluate(loaders["test"], "TEST-baseline", use_objective=False)
    epoch_results = trainer.train(return_epoch_results=True)
    final = trainer.evaluate(loaders["test"], "TEST-final", use_objective=True)

    removed = _cleanup_weights(run_dir, cfg.train.keep_intermediate_weights)
    best = run_dir / "best.pth"
    if not best.is_file() and (run_dir / "best_valid.pth").is_file():
        best = run_dir / "best_valid.pth"

    kept_weights = [
        {"file": p.name, "bytes": int(p.stat().st_size)}
        for p in sorted(run_dir.glob("*.pth"))
        if p.is_file()
    ]
    duration = round(time.time() - started, 1)
    finished_at = datetime.now().isoformat(timespec="seconds")

    payload = {
        "protocol": cfg.to_dict(),
        "backbone": cfg.backbone,
        "dataset": cfg.dataset,
        "method": cfg.method,
        "seed": cfg.seed,
        "epochs_trained": len(epoch_results["valid"]),
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_sec": duration,
        "status": "ok" if best.is_file() else "ok_no_weights",
        "baseline": baseline,
        "final": final,
        "checkpoints": {"best": str(best)} if best.is_file() else {},
        "weights": kept_weights,
        "cleanup": {
            "keep_intermediate": bool(cfg.train.keep_intermediate_weights),
            "removed": removed,
        },
        "epochs": epoch_results,
    }
    write_json(run_dir / "result.json", payload)
    try:
        record_result(cfg.output_dir, payload)
    except Exception as exc:  # summary.csv is useful but must not lose result.json
        print(f"WARNING: could not write summary.csv: {exc}")
    return payload
