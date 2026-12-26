"""Per-cell result recording.

Every run writes ``result.json`` inside its run directory and one row in
``<output_dir>/summary.csv``.  The row is de-duplicated by
``backbone_dataset_method_s<seed>`` so re-runs replace rather than duplicate.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

FIELDS = [
    "tag",
    "backbone",
    "dataset",
    "method",
    "seed",
    "epochs_trained",
    "baseline_MAE",
    "baseline_Acc-7",
    "baseline_Acc-2",
    "final_MAE",
    "final_Acc-7",
    "final_Acc-2",
    "final_Acc-2_non0",
    "final_F1",
    "final_F1_non0",
    "final_many_mae",
    "final_mid_mae",
    "final_few_mae",
    "final_flip",
    "delta_MAE",
    "delta_Acc-7",
    "delta_Acc-2",
    "duration_sec",
    "status",
    "checkpoint",
]


def _get(d: Dict[str, Any], key: str, default: Any = "") -> Any:
    value = (d or {}).get(key, default)
    if isinstance(value, float):
        return round(value, 6)
    return value


def row_from_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    base = payload.get("baseline") or {}
    final = payload.get("final") or {}
    base_mae = base.get("MAE")
    final_mae = final.get("MAE")
    base_a7 = base.get("Acc-7")
    final_a7 = final.get("Acc-7")
    base_a2 = base.get("Acc-2")
    final_a2 = final.get("Acc-2")
    tag = f"{payload.get('backbone')}_{payload.get('dataset')}_{payload.get('method')}_s{payload.get('seed')}"
    return {
        "tag": tag,
        "backbone": payload.get("backbone", ""),
        "dataset": payload.get("dataset", ""),
        "method": payload.get("method", ""),
        "seed": payload.get("seed", ""),
        "epochs_trained": payload.get("epochs_trained", ""),
        "baseline_MAE": _get(base, "MAE"),
        "baseline_Acc-7": _get(base, "Acc-7"),
        "baseline_Acc-2": _get(base, "Acc-2"),
        "final_MAE": _get(final, "MAE"),
        "final_Acc-7": _get(final, "Acc-7"),
        "final_Acc-2": _get(final, "Acc-2"),
        "final_Acc-2_non0": _get(final, "Acc-2_non0"),
        "final_F1": _get(final, "F1"),
        "final_F1_non0": _get(final, "F1_non0"),
        "final_many_mae": _get(final, "many_mae"),
        "final_mid_mae": _get(final, "mid_mae"),
        "final_few_mae": _get(final, "few_mae"),
        "final_flip": _get(final, "flip"),
        "delta_MAE": round(final_mae - base_mae, 6) if isinstance(base_mae, float) and isinstance(final_mae, float) else "",
        "delta_Acc-7": round(final_a7 - base_a7, 6) if isinstance(base_a7, float) and isinstance(final_a7, float) else "",
        "delta_Acc-2": round(final_a2 - base_a2, 6) if isinstance(base_a2, float) and isinstance(final_a2, float) else "",
        "duration_sec": payload.get("duration_sec", ""),
        "status": payload.get("status", ""),
        "checkpoint": (payload.get("checkpoints") or {}).get("best", ""),
    }


def record_result(output_dir: str | Path, payload: Dict[str, Any]) -> Path:
    """Append/replace one row in ``summary.csv`` (file-locked)."""
    path = Path(output_dir) / "summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    new_row = row_from_payload(payload)

    lock = open(lock_path, "w", encoding="utf-8")
    try:
        try:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - non-POSIX fallback
            pass

        rows: List[Dict[str, Any]] = []
        if path.is_file():
            with open(path, "r", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
        rows = [r for r in rows if r.get("tag") != new_row["tag"]]
        rows.append(new_row)
        rows.sort(key=lambda r: (str(r.get("dataset")), str(r.get("method")), str(r.get("seed"))))
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in FIELDS})
    finally:
        lock.close()
    return path
