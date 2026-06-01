"""
layers.py
---------
Task 1 -- the three fundamental invertible building blocks of a Glow flow step,
each implemented from scratch (no `nflows`/pre-built flow layers).

Every layer follows the same contract:

    forward(x)            -> (y,  logdet)     # data -> latent direction (training)
    inverse(y)            -> x                # latent -> data direction (sampling)

`logdet` is a tensor of shape [B] giving the per-sample log|det Jacobian| of the
forward map, accumulated by the model to form the change-of-variables term.

Reference (assignment Table 1), with x,y of shape [B,C,H,W]:

  ActNorm          y = (x + t) * s            logdet = H*W * sum_c log|s_c|
  Invertible 1x1   y = W x  (over channels)   logdet = H*W * log|det W|
  Affine Coupling  ya=xa ; yb=xb*exp(s)+t     logdet = sum(s)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
#  ActNorm
# --------------------------------------------------------------------------- #
class ActNorm(nn.Module):
    """Channel-wise affine normalisation with data-dependent initialisation.

    We parameterise the scale as s = exp(logs).  This is mathematically
    equivalent to storing s directly but guarantees s > 0, so log|s| = logs and
    the layer can never become non-invertible.  The data-dependent init solves
    exactly the assignment's t = -mu_c , s = 1/(sigma_c + eps).
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.logs = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))

    @torch.no_grad()
    def _data_init(self, x: torch.Tensor):
        # channel-wise stats over batch + spatial dims  (dims 0,2,3)
        mu = x.mean(dim=(0, 2, 3), keepdim=True)
        sigma = x.std(dim=(0, 2, 3), keepdim=True)
        self.bias.data.copy_(-mu)                       # t = -mu_c
        self.logs.data.copy_(-torch.log(sigma + self.eps))  # s = 1/(sigma+eps)
        self.initialized.fill_(1)

    def forward(self, x: torch.Tensor):
        if self.initialized.item() == 0 and self.training:
            self._data_init(x)
        s = torch.exp(self.logs)
        y = (x + self.bias) * s
        H, W = x.shape[2], x.shape[3]
        logdet = H * W * self.logs.sum() * x.new_ones(x.shape[0])
        return y, logdet

    def inverse(self, y: torch.Tensor):
        s = torch.exp(self.logs)
        x = y / s - self.bias
        return x


# --------------------------------------------------------------------------- #
#  Invertible 1x1 convolution
# --------------------------------------------------------------------------- #
class InvConv1x1(nn.Module):
    """Learnable channel mixing.  W is square [C,C], initialised orthogonal.
    The exact log-determinant is obtained with torch.linalg.slogdet(W)."""

    def __init__(self, num_channels: int):
        super().__init__()
        w = torch.empty(num_channels, num_channels)
        nn.init.orthogonal_(w)
        self.W = nn.Parameter(w)

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        weight = self.W.view(C, C, 1, 1)
        y = F.conv2d(x, weight)
        sign, logabsdet = torch.linalg.slogdet(self.W)
        logdet = H * W * logabsdet * x.new_ones(B)
        return y, logdet

    def inverse(self, y: torch.Tensor):
        B, C, H, W = y.shape
        W_inv = torch.inverse(self.W).view(C, C, 1, 1)
        x = F.conv2d(y, W_inv)
        return x


# --------------------------------------------------------------------------- #
#  Coupling network NN(.)  -- a small residual CNN
# --------------------------------------------------------------------------- #
class CouplingNet(nn.Module):
    """3-conv residual network that maps xa (Ca channels) -> (logs, t),
    each with Ca channels.  Uses GroupNorm + ReLU.  The final conv is
    zero-initialised so that each coupling layer starts as the identity
    transform -- this is the single most important trick for stable Glow
    training."""

    def __init__(self, in_ch: int, hidden: int):
        super().__init__()
        groups = _groups_for(hidden)
        self.conv_in = nn.Conv2d(in_ch, hidden, 3, padding=1)
        self.norm_in = nn.GroupNorm(groups, hidden)
        self.conv_mid = nn.Conv2d(hidden, hidden, 1)
        self.norm_mid = nn.GroupNorm(groups, hidden)
        self.conv_out = nn.Conv2d(hidden, 2 * in_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x):
        h = F.relu(self.norm_in(self.conv_in(x)))
        h = h + F.relu(self.norm_mid(self.conv_mid(h)))   # residual connection
        h = self.conv_out(h)
        logs, t = h.chunk(2, dim=1)
        # gentle stabilisation: keep log-scale in a sane range without changing
        # the "NN outputs slog directly" semantics at init (tanh(0)=0).
        logs = 2.0 * torch.tanh(logs / 2.0)
        return logs, t


def _groups_for(channels: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


# --------------------------------------------------------------------------- #
#  Affine coupling layer
# --------------------------------------------------------------------------- #
class AffineCoupling(nn.Module):
    """Splits channels into (xa, xb).  xa passes through untouched and
    conditions an affine transform of xb.  The Jacobian is triangular, so the
    log-det is simply the sum of the log-scales."""

    def __init__(self, num_channels: int, hidden: int):
        super().__init__()
        assert num_channels % 2 == 0, "coupling needs an even channel count"
        self.ca = num_channels // 2
        self.net = CouplingNet(self.ca, hidden)

    def forward(self, x: torch.Tensor):
        xa, xb = x.chunk(2, dim=1)
        logs, t = self.net(xa)
        yb = xb * torch.exp(logs) + t
        y = torch.cat([xa, yb], dim=1)
        logdet = logs.flatten(1).sum(1)
        return y, logdet

    def inverse(self, y: torch.Tensor):
        ya, yb = y.chunk(2, dim=1)
        logs, t = self.net(ya)
        xb = (yb - t) * torch.exp(-logs)
        x = torch.cat([ya, xb], dim=1)
        return x
