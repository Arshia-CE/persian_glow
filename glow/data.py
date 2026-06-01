"""
data.py
-------
Data loading, pre-processing and (de)quantisation for the KNTU Persian-digit
dataset (binary 65x65 PNGs, organised in folders 0/ .. 9/).

Pipeline for one image, with every step's log-determinant accounted for so the
final negative log-likelihood is an *exact* density (and convertible to bits/dim):

    PNG (65x65, {0,1})
      -> resize to 64x64                        (deterministic, no logdet)
      -> uniform dequantisation  x + U(0,1)      (turns discrete -> continuous)
      -> scale into [0,1]        / n_bins
      -> optional logit map      logit(a+(1-2a)x) (maps [0,1] -> R, logdet tracked)

The forward preprocessing `preprocess()` returns (y, logdet_preprocess) and the
inverse `postprocess()` maps a latent-space tensor back to a [0,1] image for display.
"""

import os
import zipfile
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image

from .config import GlowConfig


# --------------------------------------------------------------------------- #
#  Extraction helper
# --------------------------------------------------------------------------- #
def ensure_extracted(cfg: GlowConfig) -> str:
    """Extract the dataset zip once into cfg.data_root and return the folder
    that directly contains the digit class sub-directories."""
    os.makedirs(cfg.data_root, exist_ok=True)
    # Already extracted?  (look for any of the class folders)
    if any(os.path.isdir(os.path.join(cfg.data_root, str(d))) for d in range(10)):
        return cfg.data_root
    with zipfile.ZipFile(cfg.zip_path, "r") as zf:
        zf.extractall(cfg.data_root)
    # Some zips nest everything under a single top folder; resolve that.
    if not any(os.path.isdir(os.path.join(cfg.data_root, str(d))) for d in range(10)):
        for name in os.listdir(cfg.data_root):
            sub = os.path.join(cfg.data_root, name)
            if os.path.isdir(sub) and any(
                os.path.isdir(os.path.join(sub, str(d))) for d in range(10)
            ):
                return sub
    return cfg.data_root


# --------------------------------------------------------------------------- #
#  Dataset
# --------------------------------------------------------------------------- #
class PersianDigits(Dataset):
    """Returns (image_tensor in [0,1] with shape [1,H,W], label)."""

    def __init__(self, cfg: GlowConfig):
        self.cfg = cfg
        root = ensure_extracted(cfg)
        self.samples: List[Tuple[str, int]] = []
        for label in range(10):
            cls_dir = os.path.join(root, str(label))
            if not os.path.isdir(cls_dir):
                continue
            for fn in os.listdir(cls_dir):
                if fn.lower().endswith(".png"):
                    self.samples.append((os.path.join(cls_dir, fn), label))
        if not self.samples:
            raise RuntimeError(f"No PNGs found under {root}")
        self.samples.sort()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("L")
        if img.size != (self.cfg.image_size, self.cfg.image_size):
            img = img.resize((self.cfg.image_size, self.cfg.image_size), Image.NEAREST)
        x = torch.from_numpy(_to_float(img))           # [H,W] in {0,1}
        x = x.unsqueeze(0)                              # [1,H,W]
        return x, label


def _to_float(img: Image.Image) -> "np.ndarray":
    import numpy as np
    a = np.asarray(img, dtype="float32")
    a = (a > 127).astype("float32")   # robustly binarise -> {0.,1.}
    return a


# --------------------------------------------------------------------------- #
#  Dataloaders
# --------------------------------------------------------------------------- #
def make_loaders(cfg: GlowConfig) -> Tuple[DataLoader, DataLoader, PersianDigits]:
    ds = PersianDigits(cfg)
    n_val = int(len(ds) * cfg.val_fraction)
    n_train = len(ds) - n_val
    g = torch.Generator().manual_seed(cfg.seed)
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=g)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, drop_last=True, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, drop_last=False, pin_memory=False,
    )
    return train_loader, val_loader, ds


# --------------------------------------------------------------------------- #
#  (De)quantisation + logit preprocessing  (log-det aware)
# --------------------------------------------------------------------------- #
def preprocess(x: torch.Tensor, cfg: GlowConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    x : [B,C,H,W] pixel values in {0,1} (binary digits).
    Returns (y in R^{B,C,H,W}, logdet[B]) where logdet is the per-sample
    log|det d y / d x_pixel| of the whole preprocessing map.
    """
    B = x.shape[0]
    n_bins = cfg.n_bins
    logdet = x.new_zeros(B)

    # 1) uniform dequantisation:  x_pixel in {0..n_bins-1}  ->  + U(0,1)
    x = x * (n_bins - 1)                 # {0,1} -> {0, n_bins-1}
    x = x + torch.rand_like(x)           # add uniform noise
    # 2) scale to [0,1)
    x = x / n_bins
    #    d/dpixel of (pixel*(n_bins-1)+u)/n_bins  ->  jacobian is diagonal.
    #    The dequant + scaling contributes -D*log(n_bins) (constant) to logdet;
    #    we fold it in so bits/dim is correct.
    D = x[0].numel()
    logdet = logdet - D * torch.log(torch.tensor(float(n_bins), device=x.device))

    if cfg.use_logit:
        a = cfg.logit_alpha
        x = a + (1 - 2 * a) * x          # squeeze away from exact 0/1
        y = torch.log(x) - torch.log1p(-x)         # logit
        # logdet of logit(a+(1-2a)x): sum over dims of log((1-2a)/(x(1-x)))
        ld = (torch.log(torch.tensor(1 - 2 * a, device=x.device))
              - torch.log(x) - torch.log1p(-x))
        logdet = logdet + ld.flatten(1).sum(1)
        return y, logdet

    # no logit: centre to roughly [-0.5, 0.5]
    y = x - 0.5
    return y, logdet


def postprocess(y: torch.Tensor, cfg: GlowConfig) -> torch.Tensor:
    """Map a latent-image tensor back to [0,1] for visualisation (inverse of
    the deterministic part of `preprocess`)."""
    if cfg.use_logit:
        a = cfg.logit_alpha
        x = torch.sigmoid(y)
        x = (x - a) / (1 - 2 * a)
    else:
        x = y + 0.5
    return x.clamp(0.0, 1.0)
