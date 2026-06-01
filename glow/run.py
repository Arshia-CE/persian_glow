"""
run.py
------
Headless end-to-end driver: trains Glow on the Persian digits and writes all
three required artifacts (optimization curve, sample grid, latent interpolation)
plus the diagnostics plot and the model checkpoint into the run directory.

Runs start-to-finish out of the box:

    python run.py                 # full assignment config (L=2, K=8)
    python run.py --quick         # fast smoke run
    python run.py --epochs 30 --k 8 --hidden 128 --batch 64
"""

import argparse
import os
import matplotlib
matplotlib.use("Agg")            # headless
import matplotlib.pyplot as plt
import torch

from glow import GlowConfig, Glow, make_loaders, viz
from glow.train import train as train_glow, load_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--levels", type=int, default=2)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=0.7)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = GlowConfig(
        L=args.levels, K=args.k, hidden_channels=args.hidden,
        batch_size=args.batch, lr=args.lr,
        n_epochs=args.epochs if args.epochs is not None else 20,
    )
    if args.quick:
        cfg.K = min(cfg.K, 4)
        cfg.hidden_channels = 64
        cfg.n_epochs = args.epochs if args.epochs is not None else 1
        cfg.batch_size = 32

    os.makedirs(cfg.out_dir, exist_ok=True)
    print("config:", cfg)

    train_loader, val_loader, dataset = make_loaders(cfg)
    print(f"dataset: {len(dataset)} images")

    model = Glow(cfg).to(cfg.device)
    print(f"latent shapes: {model.latent_shapes} | "
          f"params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    history = train_glow(model, train_loader, val_loader, cfg)

    # ---- artifacts ----
    viz.optimization_curve(history).savefig(
        os.path.join(cfg.out_dir, "artifact_optimization_curve.png"), dpi=130)
    viz.diagnostics_curve(history).savefig(
        os.path.join(cfg.out_dir, "diagnostics_per_level.png"), dpi=130)

    fig, _ = viz.sample_grid(model, n=64, nrow=8,
                             temperature=args.temperature, device=cfg.device)
    fig.savefig(os.path.join(cfg.out_dir, "artifact_sample_grid.png"), dpi=130)

    z0, z1 = viz.sample_two_latents(model, temperature=args.temperature, device=cfg.device)
    fig, _ = viz.latent_interpolation(model, z0, z1, steps=10, device=cfg.device)
    fig.savefig(os.path.join(cfg.out_dir, "artifact_interpolation.png"), dpi=130)

    print("artifacts + checkpoint written to:", cfg.out_dir)


if __name__ == "__main__":
    main()
