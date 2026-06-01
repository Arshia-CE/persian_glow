"""
viz.py
------
The three empirical artifacts required by Task 3:

  1. optimization_curve  -- train vs validation NLL across epochs
  2. latent_interpolation -- linear walk between two sampled digits' latents
  3. sample_grid          -- 8x8 grid of fresh samples from the prior

Plus a small diagnostics plot of the per-level prior / log-det traces.
All functions return a matplotlib Figure so the notebook can show or save them.
"""

from typing import Dict, List

import torch
import numpy as np
import matplotlib.pyplot as plt


def optimization_curve(history: Dict):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    # epoch-level train vs val NLL
    ep = history["epoch"]
    ax[0].plot(ep, history["epoch_train_nll"], "-o", label="train NLL", ms=3)
    ax[0].plot(ep, history["val_nll"], "-s", label="val NLL", ms=3)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("NLL (nats / image)")
    ax[0].set_title("Training vs Validation NLL"); ax[0].legend(); ax[0].grid(alpha=.3)
    # iteration-level running train NLL
    ax[1].plot(history["iter"], history["train_nll"], lw=1)
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("running train NLL")
    ax[1].set_title("Running Train NLL (every log step)"); ax[1].grid(alpha=.3)
    fig.tight_layout()
    return fig


def diagnostics_curve(history: Dict):
    """Per-level prior log-prob and per-level log-det over iterations -- used to
    confirm gradients/contributions don't vanish across the deep blocks."""
    its = history["iter"]
    logpz = np.array(history["level_logpz"])      # [n_log, L]
    logdet = np.array(history["level_logdet"])    # [n_log, L]
    L = logpz.shape[1] if logpz.ndim == 2 else 1
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for i in range(L):
        ax[0].plot(its, logpz[:, i], label=f"level {i+1}")
        ax[1].plot(its, logdet[:, i], label=f"level {i+1}")
    ax[0].set_title("Per-level Gaussian log-prior  log p_Z(z_i)")
    ax[1].set_title("Per-level log-determinant")
    for a in ax:
        a.set_xlabel("iteration"); a.legend(); a.grid(alpha=.3)
    fig.tight_layout()
    return fig


def _grid(images: torch.Tensor, nrow: int):
    """images: [N,1,H,W] in [0,1] -> single [H*r, W*c] canvas."""
    images = images.detach().cpu().clamp(0, 1)
    N, C, H, W = images.shape
    ncol = int(np.ceil(N / nrow))
    canvas = torch.ones(nrow * H, ncol * W)
    for idx in range(N):
        r, c = idx // ncol, idx % ncol
        canvas[r*H:(r+1)*H, c*W:(c+1)*W] = images[idx, 0]
    return canvas.numpy()


def sample_grid(model, n: int = 64, nrow: int = 8, temperature: float = 0.7,
                device=None):
    imgs = model.sample(n, temperature=temperature, device=device)
    canvas = _grid(imgs, nrow)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"{n} samples from prior (T={temperature})")
    ax.axis("off")
    fig.tight_layout()
    return fig, imgs


def latent_interpolation(model, z_start_list, z_end_list, steps: int = 10,
                         device=None):
    """Linear interpolation z_a = (1-a) z_start + a z_end across `steps` and
    decode each through the reverse pass.  z_*_list are per-level latent lists
    for a SINGLE sample (batch dim = 1)."""
    device = device or next(model.parameters()).device
    z0 = model.flatten_latents(z_start_list).to(device)   # [1,D]
    z1 = model.flatten_latents(z_end_list).to(device)
    alphas = torch.linspace(0, 1, steps, device=device).view(-1, 1)
    z_interp = (1 - alphas) * z0 + alphas * z1            # [steps, D]
    z_list = model.unflatten_latents(z_interp)
    imgs = model.inverse(z_list)                           # [steps,1,H,W]
    canvas = _grid(imgs, nrow=1)
    fig, ax = plt.subplots(figsize=(1.4 * steps, 1.8))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Latent-space interpolation")
    ax.axis("off")
    fig.tight_layout()
    return fig, imgs


def sample_two_latents(model, temperature: float = 0.7, device=None):
    """Convenience: draw two random single-sample latent lists for interpolation."""
    device = device or next(model.parameters()).device
    def one():
        return [temperature * torch.randn(1, *s, device=device)
                for s in model.latent_shapes]
    return one(), one()
