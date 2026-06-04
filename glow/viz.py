from typing import Dict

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
    if logpz.ndim == 1:
        logpz = logpz[:, None]
        logdet = logdet[:, None]
    L = logpz.shape[1]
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


def _grid(images: torch.Tensor, nrow: int, pad: int = 2, pad_value: float = 1.0):
    """images: [N,1,H,W] in [0,1] -> single canvas with `pad`-pixel separators
    (white by default) drawn between tiles and around the border, so each
    individual sample is clearly delineated."""
    images = images.detach().cpu().clamp(0, 1)
    N, _, H, W = images.shape
    ncol = int(np.ceil(N / nrow))
    Hc = nrow * H + pad * (nrow + 1)
    Wc = ncol * W + pad * (ncol + 1)
    canvas = torch.full((Hc, Wc), float(pad_value))
    for idx in range(N):
        r, c = idx // ncol, idx % ncol
        y0 = pad + r * (H + pad)
        x0 = pad + c * (W + pad)
        canvas[y0:y0 + H, x0:x0 + W] = images[idx, 0]
    return canvas.numpy()


def sample_grid(model, n: int = 64, nrow: int = 8, temperature: float = 0.7,
                device=None, binarize: bool = False, threshold: float = 0.5,
                pad: int = 2):
    """Draw n samples and tile them. `binarize=True` thresholds each pixel at
    `threshold` (legitimate here: the digits are 1-bit, and dequantisation maps
    black->[0,0.5), white->[0.5,1)), which removes the dequantisation speckle so
    the digit shape is visible."""
    if device:
        model.to(device)
    imgs = model.sample(n, temperature=temperature, device=device)
    shown = (imgs > threshold).float() if binarize else imgs
    canvas = _grid(shown, nrow, pad=pad, pad_value=1.0)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    extra = ", binarized" if binarize else ""
    ax.set_title(f"{n} samples from prior (T={temperature}{extra})")
    ax.axis("off")
    fig.tight_layout()
    return fig, imgs


def latent_interpolation(model, z_start_list, z_end_list, steps: int = 10,
                         device=None, title: str = "Latent-space interpolation",
                         binarize: bool = False, threshold: float = 0.5):
    """Linear interpolation z_a = (1-a) z_start + a z_end across `steps` and
    decode each through the reverse pass.  z_*_list are per-level latent lists
    for a SINGLE sample (batch dim = 1)."""
    device = device or next(model.parameters()).device
    model.to(device)
    z0 = model.flatten_latents(z_start_list).to(device)   # [1,D]
    z1 = model.flatten_latents(z_end_list).to(device)
    alphas = torch.linspace(0, 1, steps, device=device).view(-1, 1)
    z_interp = (1 - alphas) * z0 + alphas * z1            # [steps, D]
    z_list = model.unflatten_latents(z_interp)
    imgs = model.inverse(z_list)                           # [steps,1,H,W]
    shown = (imgs > threshold).float() if binarize else imgs
    canvas = _grid(shown, nrow=1)
    fig, ax = plt.subplots(figsize=(1.4 * steps, 1.8))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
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