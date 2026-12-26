"""Dataset-level POLAR hyper-parameters (Table A.8 and Appendix A).

A single per-dataset setting is shared across all five backbones, following the
published POLAR configuration:

* PAC (label space): inverse-density exponent ``gamma`` 0.5 / 1.0 and polarity
  flip penalty ``lambda`` 4.0 / 2.0 on CMU-MOSI / CMU-MOSEI;
* S-GOMR (feature space): ``K`` = 50 / 35 buckets, contrastive temperature
  ``tau`` 0.01 / 0.1, geometric weights ``(w1, w2, w3, w4)``, and EMA momentum
  ``rho`` 0.9 / 0.6 with start epoch 0 / 3;
* shared defaults: ``(alpha_smo, beta_smo) = (0.3, 0.1)``, ``M = 1000`` random
  unit reference directions, ``N^s =`` batch size, ``delta_m = 0.3``,
  ``(alpha1, alpha2, alpha3) = (1, 1, 2)``.
"""

from copy import deepcopy

PAPER = {
    "mosi": dict(
        proj_dim=128,
        num_bins=50,
        label_range=(-3.0, 3.0),
        pac_bins=30,
        pac_sigma=1.5,
        pac_gamma=0.5,
        polarity_margin=0.3,
        polarity_weight=4.0,
        w_main=1.0,
        w_shared_logit=1.0,
        w_specific=2.0,
        sgomr_warmup_epochs=0,
        w_con=0.006,
        w_uni=0.0001,
        w_smo=0.005,
        w_ord=0.005,
        temperature=0.01,
        num_ref_points=1000,
        smo_alpha=0.3,
        smo_beta=0.1,
        nfsc_momentum=0.9,
        nfsc_start_update=0,
        surrogate_in_projected_space=False,
        streams=("fused", "shared"),
    ),
    "mosei": dict(
        proj_dim=128,
        num_bins=35,
        label_range=(-3.0, 3.0),
        pac_bins=30,
        pac_sigma=1.5,
        pac_gamma=1.0,
        polarity_margin=0.3,
        polarity_weight=2.0,
        w_main=1.0,
        w_shared_logit=1.0,
        w_specific=2.0,
        sgomr_warmup_epochs=0,
        w_con=0.01,
        w_uni=0.001,
        w_smo=0.02,
        w_ord=0.005,
        temperature=0.1,
        num_ref_points=1000,
        smo_alpha=0.3,
        smo_beta=0.1,
        nfsc_momentum=0.6,
        nfsc_start_update=3,
        surrogate_in_projected_space=False,
        streams=("fused", "shared"),
    ),
}


def get_preset(dataset: str) -> dict:
    """Return the paper's dataset-level settings (Table A.8)."""
    dataset = dataset.lower()
    if dataset not in PAPER:
        raise KeyError(f"Unknown dataset '{dataset}', expected one of {list(PAPER)}")
    return deepcopy(PAPER[dataset])
