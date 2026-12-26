"""Spherical Geodesic Ordinal Manifold Regularization (S-GOMR), Eq.(6)-(10).

For one feature stream:

    z_i = normalize(psi(v_i))                       # unit vector in S^127
    C_k = normalize(mean_{i in S_k} z_i)            # live centroid, Eq.(6)
    C_k = stopgrad(normalize(psi(mu_k^last)))  if S_k empty   # Eq.(6)

The four geometric terms (contrastive, smoothness, ordinal, coverage) follow
Eq.(7)-(10); ``sgomr_loss`` combines them with the dataset-level weights from
Table A.8.  The projector and prototype memory are passed in by the plugin.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=1)


def bin_index(
    labels: torch.Tensor,
    num_bins: int,
    label_range: Tuple[float, float] = (-3.0, 3.0),
) -> torch.Tensor:
    lo, hi = float(label_range[0]), float(label_range[1])
    labels = labels.reshape(-1)
    idx = torch.floor((labels - lo) / (hi - lo) * num_bins).long()
    return idx.clamp(0, num_bins - 1)


def batch_centroids(
    features: torch.Tensor,
    bucket_idx: torch.Tensor,
    num_bins: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``[K, D]`` centroids and a boolean ``[K]`` occupancy mask."""
    dim = features.size(1)
    sums = torch.zeros(num_bins, dim, device=features.device, dtype=features.dtype)
    counts = torch.zeros(num_bins, device=features.device, dtype=features.dtype)
    sums.index_add_(0, bucket_idx, features)
    counts.index_add_(0, bucket_idx, torch.ones_like(bucket_idx, dtype=features.dtype))
    centroids = sums / counts.clamp(min=1.0).unsqueeze(1)
    centroids = normalize(centroids)
    return centroids, counts > 0


def complete_centroids(
    centroids: torch.Tensor,
    occupied: torch.Tensor,
    prototype_mean: torch.Tensor,
    projector: Optional[torch.nn.Module] = None,
    surrogate_in_projected_space: bool = False,
) -> torch.Tensor:
    """Fill empty bins with the stop-gradient NFSC prior, Eq.(6)."""
    surrogate = prototype_mean.to(centroids.device)
    if not surrogate_in_projected_space:
        if projector is None:
            raise ValueError("projector is required when the prototype table is raw")
        surrogate = projector(surrogate)
    surrogate = normalize(surrogate).detach()
    return torch.where(occupied.unsqueeze(1), centroids, surrogate)


def smooth_loss(
    centroids: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.1,
) -> torch.Tensor:
    """Eq.(8): ``-alpha * sum_k <C_k, C_{k+1}> + beta * Var({s_k})``."""
    centroids = normalize(centroids)
    if centroids.size(0) < 2:
        return centroids.new_zeros(())
    adjacent = (centroids[1:] * centroids[:-1]).sum(dim=1)
    return -float(alpha) * adjacent.sum() + float(beta) * adjacent.var(unbiased=False)


def uniformity_loss(centroids: torch.Tensor, reference_points: torch.Tensor) -> torch.Tensor:
    """Eq.(10): ``1 - (1/M) sum_m max_k <C_k, p_m>``."""
    centroids = normalize(centroids)
    points = normalize(reference_points.to(centroids.device))
    cosine = centroids @ points.t()          # [K, M]
    return 1.0 - cosine.max(dim=0).values.mean()


def contrastive_loss(
    features: torch.Tensor,
    bucket_idx: torch.Tensor,
    centroids: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Eq.(7): positive anchor is the centroid of the sample's own bin."""
    features = normalize(features)
    centroids = normalize(centroids.detach())
    logits = features @ centroids.t() / float(temperature)      # [N, K]
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    target = log_prob[torch.arange(features.size(0), device=features.device), bucket_idx]
    return -target.mean()


def ordinal_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_samples: Optional[int] = None,
) -> torch.Tensor:
    """Eq.(9): match normalised pairwise feature distances to label distances.

    ``num_samples`` defaults to ``None`` (the full batch, i.e. ``N^s`` = batch
    size as specified in Appendix A).
    """
    n = features.size(0)
    if n < 2:
        return features.new_zeros(())
    n_sub = n if num_samples is None else min(int(num_samples), n)
    idx = torch.randperm(n, device=features.device)[:n_sub]
    f = features[idx]
    y = labels.reshape(-1)[idx].float()

    d_f = torch.cdist(f, f, p=2)
    d_l = torch.abs(y.unsqueeze(0) - y.unsqueeze(1))
    d_f = d_f / (d_f.max() + 1e-8)
    d_l = d_l / (d_l.max() + 1e-8)
    return F.mse_loss(d_f, d_l)


def sgomr_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    projector: torch.nn.Module,
    prototype_mean: torch.Tensor,
    reference_points: torch.Tensor,
    num_bins: int,
    label_range: Tuple[float, float] = (-3.0, 3.0),
    temperature: float = 0.1,
    ordinal_samples: Optional[int] = None,
    smo_alpha: float = 0.3,
    smo_beta: float = 0.1,
    surrogate_in_projected_space: bool = False,
) -> dict:
    """Compute the four S-GOMR terms for a single feature stream."""
    labels = labels.reshape(-1)
    bucket_idx = bin_index(labels, num_bins, label_range)

    # Projection into S^127, then Eq.(6) prototype construction.
    projected = normalize(projector(features))
    centroids, occupied = batch_centroids(projected, bucket_idx, num_bins)
    centroids = complete_centroids(
        centroids,
        occupied,
        prototype_mean,
        projector=projector,
        surrogate_in_projected_space=surrogate_in_projected_space,
    )

    con = contrastive_loss(projected, bucket_idx, centroids, temperature)
    uni = uniformity_loss(centroids, reference_points)
    smo = smooth_loss(centroids, alpha=smo_alpha, beta=smo_beta)
    ordinal = ordinal_loss(projected, labels, num_samples=ordinal_samples)
    return {
        "con": con,
        "uni": uni,
        "smo": smo,
        "ord": ordinal,
        "num_empty": int((~occupied).sum().item()),
    }
