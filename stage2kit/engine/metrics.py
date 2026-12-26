"""Standard MSA regression metrics (MOSI / MOSEI protocol).

Binary metrics follow the standard MSA evaluation convention:

* ``Acc-2`` / ``F1``: has-zero split, predicted sign (``>= 0``) vs. true sign,
  evaluated on *all* test samples; F1 is the (binary) weighted F1.
* ``Acc-2_non0`` / ``F1_non0``: same but excluding samples whose ground-truth
  label is exactly 0.
* ``Acc-3/5/7``: clip to [-1,1] / [-2,2] / [-3,3], round, exact match.
* ``MAE`` / ``Corr``: continuous regression metrics.
"""

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import f1_score


def _to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x).reshape(-1).astype(np.float64)


def _binary(pred, true):
    pred_bin = (pred >= 0).astype(int)
    true_bin = (true >= 0).astype(int)
    acc = float((pred_bin == true_bin).mean())
    f1 = float(f1_score(true_bin, pred_bin, average="weighted"))
    return acc, f1


def _multiclass_acc(pred, true, half):
    pred_c = np.clip(np.round(np.clip(pred, -half, half)), -half, half).astype(int)
    true_c = np.clip(np.round(np.clip(true, -half, half)), -half, half).astype(int)
    return float((pred_c == true_c).mean())


def compute_metrics(pred, true) -> dict:
    pred = _to_numpy(pred)
    true = _to_numpy(true)

    mae = float(np.abs(pred - true).mean())
    if pred.size > 1 and pred.std() > 0 and true.std() > 0:
        corr = float(pearsonr(pred, true)[0])
    else:
        corr = 0.0

    acc2, f1 = _binary(pred, true)
    keep = true != 0
    if keep.sum() > 0:
        acc2_non0, f1_non0 = _binary(pred[keep], true[keep])
    else:
        acc2_non0, f1_non0 = 0.0, 0.0

    # Interval-wise conditional MAEs (Many/Mid/Few) and Flip Rate on |y| > 0.3,
    # following the POLAR evaluation protocol (Section 4.1).
    abs_true = np.abs(true)

    def _bucket(mask):
        return float(np.abs(pred[mask] - true[mask]).mean()) if mask.any() else float("nan")

    many_mae = _bucket(abs_true <= 1.0)
    mid_mae = _bucket((abs_true > 1.0) & (abs_true <= 2.0))
    few_mae = _bucket(abs_true > 2.0)
    flip_mask = abs_true > 0.3
    flip = (
        float((np.sign(pred[flip_mask]) != np.sign(true[flip_mask])).mean())
        if flip_mask.any()
        else float("nan")
    )

    return {
        "MAE": mae,
        "Corr": corr,
        "Acc-2": acc2,
        "F1": f1,
        "Acc-2_non0": acc2_non0,
        "F1_non0": f1_non0,
        "Acc-3": _multiclass_acc(pred, true, 1),
        "Acc-5": _multiclass_acc(pred, true, 2),
        "Acc-7": _multiclass_acc(pred, true, 3),
        "many_mae": many_mae,
        "mid_mae": mid_mae,
        "few_mae": few_mae,
        "flip": flip,
    }
