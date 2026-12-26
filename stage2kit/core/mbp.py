"""Training-only two-layer MLP projector ``psi`` (Section 3.4).

``psi(v) = W2 ReLU(W1 v + b1) + b2`` followed by L2 normalisation in S-GOMR.
The projector is only used while computing the training losses; it is not
part of the inference graph.
"""

import torch.nn as nn


class ManifoldBottleneckProjector(nn.Module):
    def __init__(self, in_dim: int, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x):
        return self.net(x)
