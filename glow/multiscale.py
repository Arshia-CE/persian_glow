from typing import List, Tuple

import torch
import torch.nn as nn

from .config import GlowConfig
from .layers import ActNorm, InvConv1x1, AffineCoupling
from .losses import gaussian_logp
from .data import preprocess, postprocess



def squeeze(x: torch.Tensor) -> torch.Tensor:
    """[B,C,H,W] -> [B,4C,H/2,W/2] by folding each 2x2 spatial block into 4
    channels.  Implemented with explicit permute+reshape so local pixel
    correlations are preserved (a naive .reshape would scramble them)."""
    B, C, H, W = x.shape
    assert H % 2 == 0 and W % 2 == 0, "squeeze needs even spatial dims"
    x = x.view(B, C, H // 2, 2, W // 2, 2)
    x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
    x = x.view(B, C * 4, H // 2, W // 2)
    return x


def unsqueeze(x: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `squeeze`: [B,4C,H,W] -> [B,C,2H,2W]."""
    B, C, H, W = x.shape
    assert C % 4 == 0, "unsqueeze needs channels divisible by 4"
    x = x.view(B, C // 4, 2, 2, H, W)
    x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
    x = x.view(B, C // 4, H * 2, W * 2)
    return x



class FlowStep(nn.Module):
    """ActNorm -> Invertible 1x1 Conv -> Affine Coupling."""

    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.actnorm = ActNorm(channels)
        self.invconv = InvConv1x1(channels)
        self.coupling = AffineCoupling(channels, hidden)

    def forward(self, x):
        logdet = x.new_zeros(x.shape[0])
        x, ld = self.actnorm(x);   logdet = logdet + ld
        x, ld = self.invconv(x);   logdet = logdet + ld
        x, ld = self.coupling(x);  logdet = logdet + ld
        return x, logdet

    def inverse(self, y):
        y = self.coupling.inverse(y)
        y = self.invconv.inverse(y)
        y = self.actnorm.inverse(y)
        return y




class Glow(nn.Module):
    def __init__(self, cfg: GlowConfig):
        super().__init__()
        self.cfg = cfg
        self.L = cfg.L
        self.K = cfg.K

        self.levels = nn.ModuleList()
        self.latent_shapes: List[Tuple[int, int, int]] = []

        c = cfg.in_channels
        size = cfg.image_size
        for level in range(cfg.L):
            c *= 4          # squeeze quadruples channels
            size //= 2      # and halves spatial size
            steps = nn.ModuleList(
                [FlowStep(c, cfg.hidden_channels) for _ in range(cfg.K)]
            )
            self.levels.append(steps)
            if level < cfg.L - 1:
                self.latent_shapes.append((c // 2, size, size))  # factored-out z_i
                c = c // 2                                        # half continues
            else:
                self.latent_shapes.append((c, size, size))       # final z_L

    
    def forward(self, x: torch.Tensor, return_diagnostics: bool = False):
        """x: raw binary digits [B,1,H,W] in {0,1}.
        Returns (z_list, log_pz[B], logdet[B]) or, with return_diagnostics=True,
        also a dict of per-level prior log-probs and per-level log-determinants
        (means over the batch) for the Task-3 transparency logging."""
        y, logdet = preprocess(x, self.cfg)
        log_pz = y.new_zeros(y.shape[0])
        z_list: List[torch.Tensor] = []
        diag_logpz: List[torch.Tensor] = []
        diag_logdet: List[torch.Tensor] = []

        for level in range(self.L):
            level_ld = y.new_zeros(y.shape[0])
            y = squeeze(y)
            for step in self.levels[level]:
                y, ld = step(y)
                logdet = logdet + ld
                level_ld = level_ld + ld
            if level < self.L - 1:
                z_i, y = y.chunk(2, dim=1)        # split: factor out half
                lp = gaussian_logp(z_i)
                z_list.append(z_i)
            else:
                z_i = y                           # final level: keep all
                lp = gaussian_logp(z_i)
                z_list.append(z_i)
            log_pz = log_pz + lp
            diag_logpz.append(lp.mean())
            diag_logdet.append(level_ld.mean())

        if return_diagnostics:
            # shape [1, L] so DataParallel.gather concatenates along dim 0 -> [num_gpus, L],
            # and .mean(0) in train.py then gives the correct per-level [L] averages.
            diag = {
                "level_logpz": torch.stack(diag_logpz).unsqueeze(0),   # [1, L]
                "level_logdet": torch.stack(diag_logdet).unsqueeze(0),  # [1, L]
            }
            return z_list, log_pz, logdet, diag
        return z_list, log_pz, logdet


    @torch.no_grad()
    def inverse(self, z_list: List[torch.Tensor]) -> torch.Tensor:
        """Run the cascade backwards from level L down to level 1.
        Returns images in [0,1] (postprocessed)."""
        y = z_list[self.L - 1]
        for level in reversed(range(self.L)):
            if level < self.L - 1:
                y = torch.cat([z_list[level], y], dim=1)   # un-split
            for step in reversed(self.levels[level]):
                y = step.inverse(y)
            y = unsqueeze(y)
        return postprocess(y, self.cfg)

    @torch.no_grad()
    def sample(self, n: int, temperature: float = 1.0, device=None) -> torch.Tensor:
        """Draw n images from the prior (optionally temperature-scaled)."""
        device = device or next(self.parameters()).device
        z_list = [
            temperature * torch.randn(n, *shp, device=device)
            for shp in self.latent_shapes
        ]
        return self.inverse(z_list)


    def flatten_latents(self, z_list: List[torch.Tensor]) -> torch.Tensor:
        """Concatenate the per-level latents into one [B, D] vector
        (used for interpolation)."""
        return torch.cat([z.reshape(z.shape[0], -1) for z in z_list], dim=1)

    def unflatten_latents(self, z_flat: torch.Tensor) -> List[torch.Tensor]:
        """Inverse of `flatten_latents`."""
        out, idx = [], 0
        B = z_flat.shape[0]
        for (c, h, w) in self.latent_shapes:
            d = c * h * w
            out.append(z_flat[:, idx:idx + d].reshape(B, c, h, w))
            idx += d
        return out
