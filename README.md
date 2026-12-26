# POLAR: Polarity-Aware Ordinal Latent-Manifold Adaptation and Rebalancing

![POLAR Framework](assets/polar_framework.png)

**POLAR** is a training-only adaptation framework for imbalanced continuous multimodal sentiment regression. It addresses the *center–tail seesaw* under bell-shaped label distributions: standard regression losses are dominated by the dense neutral region, degrading tail error and polarity stability.

POLAR decouples the adaptation into two complementary spaces:

- **Label space — Polarity-Aware Calibration (PAC):** LDS density reweighting emphasizes rare intensities, while a soft-margin gate suppresses sign-flip penalties inside the neutral band \(|y| \le \delta_m\).
- **Feature space — Spherical Geodesic Ordinal Manifold Regularization (S-GOMR):** a bucket-anchored spherical prototype chain preserves local ordinal geometry, with **Neighborhood Feature Statistics Calibration (NFSC)** exponential memory stabilizing sparse tail buckets.

Starting from the pre-trained checkpoint, POLAR disables the backbone's auxiliary regularizers (regularizer relaxation) and replaces the training objective. **All adaptation modules are discarded after training**, so inference is exactly equivalent to the adapted backbone with zero additional parameters or latency.

## Method Overview

Given a pre-trained backbone \(f_\theta\) with primary prediction \(\hat y\), fused representation \(v = \phi_\theta(x)\), and optional shared/private readouts, the unified adapter view routes them to:

\[
\mathcal{L}_{\text{POLAR}} = \underbrace{\alpha_1 \mathcal{L}_{\text{PAC}}(\hat y, y) + \alpha_2 \|\hat y_c - y\|_1 + \alpha_3 \mathcal{L}_{\text{PAC}}(\hat y_p, y)}_{\mathcal{L}_{\text{label}}} + \underbrace{\sum_{s \in S} \left( w_1 \mathcal{L}_{\text{con}} + w_2 \mathcal{L}_{\text{uni}} + w_3 \mathcal{L}_{\text{smo}} + w_4 \mathcal{L}_{\text{ord}} \right)}_{\mathcal{L}_{\text{GOMR}}}
\]

with \((\alpha_1, \alpha_2, \alpha_3) = (1, 1, 2)\). At epoch end, NFSC refreshes per-bucket EMA feature statistics in evaluation mode to supply detached anchors for empty buckets in the next epoch. Model selection and early stopping use **validation performance only (MAE)**; the test set is reserved for a single final evaluation.

Core implementation:

| Component | File |
|---|---|
| PAC (LDS + soft-margin polarity gate) | `POLAR/core/pac.py` |
| S-GOMR (contrastive / smoothness / ordinal / coverage) | `POLAR/core/sgomr.py` |
| NFSC (bucket EMA memory + interpolation) | `POLAR/core/prototype.py` |
| Projector \(\psi\) | `POLAR/core/mbp.py` |
| Joint objective & training-only modules | `POLAR/core/plugin.py` |
| Dataset-level hyper-parameters (Table A.8) | `POLAR/core/configs.py` |
| Adapter view & backbone adapters | `POLAR/core/view.py`, `POLAR/adapters/` |
| Standard MSA metrics | `POLAR/engine/metrics.py` |
| Unified adaptation protocol (validation-only selection) | `protocol/` |

## Installation

```bash
pip install torch numpy scipy scikit-learn tqdm pyyaml
```

Python 3.9+ and PyTorch with CUDA support are recommended. Add this repository root to `PYTHONPATH`:

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
```

## Repository Structure

```
.
├── assets/polar_framework.png     # Method overview figure
├── POLAR/                         # POLAR method implementation
│   ├── core/                      # PAC, S-GOMR, NFSC, projector, plugin, configs
│   ├── adapters/                  # DLF, Self-MM, DMD, MISA, ConFEDE adapter views
│   ├── engine/                    # Trainer and standard metrics
│   └── factory.py                 # build_plugin / build_trainer
└── protocol/                      # Unified adaptation protocol
    ├── spec.py                    # Cell configuration (validation-only selection)
    ├── objective.py               # Method slot
    ├── trainer.py                 # Validation-based model selection & early stopping
    ├── runner.py                  # Single-cell entry point
    ├── registry.py / cli.py       # Objective registry and generic CLI
    └── report.py / utils.py       # Result recording and utilities
```

## Quick Start

Every backbone exposes a `Stage2View` through a `BackboneAdapter` subclass (`POLAR/adapters/`). The view carries the primary prediction `logits`, feature streams `fused` / `shared`, optional training-only `aux_logits`, and `labels`. POLAR is attached as a training-only plugin:

```python
from POLAR.factory import build_plugin
from protocol.objective import Stage2Objective
from protocol.runner import run_cell
from protocol.spec import ProtocolConfig


class PolarObjective(Stage2Objective):
    def __init__(self, plugin):
        super().__init__()
        self.plugin = plugin

    def forward(self, view, epoch=1):
        return self.plugin.loss(view, epoch=epoch)

    def on_epoch_end(self, adapter, train_loader, epoch):
        cfg = self.plugin.cfg
        if cfg.sgomr_enabled and epoch >= cfg.sgomr_warmup_epochs and len(self.plugin.mbp) > 0:
            self.plugin.refresh(adapter, train_loader, epoch)


cfg = ProtocolConfig.from_dict({
    "backbone": "dlf",
    "dataset": "mosi",
    "train": {"lr": 5e-5, "epochs": 50, "early_stop": 8, "patience": 5, "key_eval": "MAE"},
})
adapter, loaders, _ = build_backbone(cfg)  # supplied by the backbone integration
plugin = build_plugin(adapter, loaders["train"], cfg.dataset)
result = run_cell(cfg, adapter, PolarObjective(plugin), loaders)
```

Checkpoints are selected on validation MAE, and the validation-selected checkpoint is restored at the end of training. At deployment, keep only `adapter` (the backbone); all POLAR modules are discarded.

Dataset-level POLAR settings shared across all five backbones (Table A.8):

| Parameter | CMU-MOSI | CMU-MOSEI |
|---|---|---|
| PAC inverse-density exponent \(\gamma\) | 0.5 | 1.0 |
| Polarity flip penalty \(\lambda\) | 4.0 | 2.0 |
| Prototype buckets \(K\) | 50 | 35 |
| Contrastive temperature \(\tau\) | 0.01 | 0.1 |
| Geometry weights \((w_1, w_2, w_3, w_4)\) | \((0.006, 10^{-4}, 0.005, 0.005)\) | \((0.01, 10^{-3}, 0.02, 0.005)\) |
| NFSC momentum \(\rho\) / start epoch | 0.9 / 0 | 0.6 / 3 |

Shared defaults: \(\delta_m = 0.3\), \((\alpha_1, \alpha_2, \alpha_3) = (1, 1, 2)\), \((\alpha_{\text{smo}}, \beta_{\text{smo}}) = (0.3, 0.1)\), \(M = 1000\) reference directions, \(N^s =\) batch size, 128-d spherical projector (\(S^{127}\)).

## Evaluation

`POLAR/engine/metrics.py` computes standard continuous MSA metrics: MAE, Pearson correlation, Acc-5 and Acc-7 (clip then round), Has0/Non0 binary accuracy and weighted F1, interval-wise conditional MAEs (Many \(|y| \le 1\), Mid \(1 < |y| \le 2\), Few \(|y| > 2\)), and polarity Flip Rate on \(|y| > 0.3\).

## Citation

If you use this code, please cite the POLAR paper:

```bibtex
@article{polar2026,
  title={Polarity-Aware Ordinal Rebalancing for Imbalanced Multimodal Sentiment Regression},
  author={Anonymous},
  year={2026}
}
```

## License

Released for academic research use.
