import os
import time
import math
from typing import Dict

import torch
from tqdm.auto import tqdm

from .config import GlowConfig
from .losses import nll_and_bpd
from .config import GlowConfig
from .multiscale import Glow
import dataclasses

def _set_lr(optimizer, lr):
    for g in optimizer.param_groups:
        g["lr"] = lr


def lr_at(step: int, total_steps: int, cfg: GlowConfig) -> float:
    """Linear warm-up to cfg.lr, then cosine decay down to cfg.lr_min over the
    rest of training. Decaying toward a low floor lets the model keep refining
    the coarse (deep) level after the cheap background-modelling gains flatten."""
    if step < cfg.warmup_iters:
        return cfg.lr * (step + 1) / cfg.warmup_iters
    progress = (step - cfg.warmup_iters) / max(1, total_steps - cfg.warmup_iters)
    progress = min(max(progress, 0.0), 1.0)
    return cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, cfg) -> Dict[str, float]:
    model.eval()
    tot_nll, tot_bpd, n = 0.0, 0.0, 0
    for x, _ in loader:
        x = x.to(cfg.device)
        _, log_pz, logdet = model(x)
        nll, bpd = nll_and_bpd(log_pz, logdet, cfg.data_dim)
        bs = x.shape[0]
        tot_nll += float(nll) * bs
        tot_bpd += float(bpd) * bs
        n += bs
    model.train()
    return {"nll": tot_nll / max(n, 1), "bpd": tot_bpd / max(n, 1)}


@torch.no_grad()
def data_dependent_init(model, loader, cfg):
    """Run a single training-mode minibatch so every ActNorm performs its
    data-dependent initialisation before optimisation starts."""
    model.train()
    x, _ = next(iter(loader))
    model(x.to(cfg.device))


def train(model, train_loader, val_loader, cfg: GlowConfig) -> Dict:
    os.makedirs(cfg.out_dir, exist_ok=True)
    model.to(cfg.device)

    if torch.cuda.device_count() > 1:
        tqdm.write(f"Using {torch.cuda.device_count()} GPUs via DataParallel")
        model = torch.nn.DataParallel(model)

    # trigger ActNorm data-dependent init on the first real minibatch
    data_dependent_init(model, train_loader, cfg)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    history = {
        "iter": [], "train_nll": [], "train_bpd": [],
        "level_logpz": [], "level_logdet": [],
        "epoch": [], "epoch_train_nll": [], "val_nll": [], "val_bpd": [],
    }

    global_step = 0
    running_nll = None
    total_steps = cfg.n_epochs * len(train_loader)
    t0 = time.time()

    epoch_bar = tqdm(range(cfg.n_epochs), desc="epochs", unit="ep")
    for epoch in epoch_bar:
        model.train()
        epoch_nll_sum, epoch_n = 0.0, 0

        batch_bar = tqdm(train_loader, desc=f"ep {epoch:02d}", unit="batch", leave=False)
        for x, _ in batch_bar:
            x = x.to(cfg.device)

            _set_lr(optimizer, lr_at(global_step, total_steps, cfg))

            z_list, log_pz, logdet, diag = model(x, return_diagnostics=True)
            nll, bpd = nll_and_bpd(log_pz, logdet, cfg.data_dim)

            optimizer.zero_grad(set_to_none=True)
            nll.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            nll_v = float(nll.detach())
            running_nll = nll_v if running_nll is None else 0.98 * running_nll + 0.02 * nll_v
            epoch_nll_sum += nll_v * x.shape[0]
            epoch_n += x.shape[0]

            if global_step % cfg.log_every == 0:
                _lpz = diag["level_logpz"].detach().mean(0).tolist()
                _ldet = diag["level_logdet"].detach().mean(0).tolist()
                level_logpz = _lpz if isinstance(_lpz, list) else [_lpz]
                level_logdet = _ldet if isinstance(_ldet, list) else [_ldet]
                history["iter"].append(global_step)
                history["train_nll"].append(running_nll)
                history["train_bpd"].append(float(bpd.detach()))
                history["level_logpz"].append(level_logpz)
                history["level_logdet"].append(level_logdet)
                cur_lr = optimizer.param_groups[0]["lr"]
                batch_bar.set_postfix(nll=f"{running_nll:.1f}", bpd=f"{float(bpd.detach()):.3f}", lr=f"{cur_lr:.2e}", gnorm=f"{float(grad_norm):.2f}")
                msg = (f"[ep {epoch:02d} it {global_step:05d}] "
                       f"nll(run)={running_nll:8.1f}  bpd={float(bpd.detach()):6.3f}  "
                       f"gnorm={float(grad_norm):.2f}  "
                       f"logpz/lvl={['%.0f' % v for v in level_logpz]}  "
                       f"logdet/lvl={['%.0f' % v for v in level_logdet]}")
                tqdm.write(msg)

            global_step += 1

        batch_bar.close()

        val = evaluate(model, val_loader, cfg)
        ep_train_nll = epoch_nll_sum / max(epoch_n, 1)
        history["epoch"].append(epoch)
        history["epoch_train_nll"].append(ep_train_nll)
        history["val_nll"].append(val["nll"])
        history["val_bpd"].append(val["bpd"])

        epoch_bar.set_postfix(
            train_nll=f"{ep_train_nll:.1f}",
            val_nll=f"{val['nll']:.1f}",
            val_bpd=f"{val['bpd']:.3f}",
        )
        tqdm.write(
            f"==> epoch {epoch:02d} | train_nll {ep_train_nll:8.1f} "
            f"| val_nll {val['nll']:8.1f} | val_bpd {val['bpd']:.3f} "
            f"| {time.time()-t0:5.0f}s"
        )

        save_checkpoint(model, cfg, history, global_step)

    return history


def save_checkpoint(model, cfg: GlowConfig, history: Dict, step: int):
    os.makedirs(cfg.out_dir, exist_ok=True)
    path = os.path.join(cfg.out_dir, cfg.ckpt_name)
    raw = model.module if isinstance(model, torch.nn.DataParallel) else model
    torch.save(
        {
            "model_state": raw.state_dict(),
            "cfg": cfg.__dict__,
            "latent_shapes": raw.latent_shapes,
            "history": history,
            "step": step,
        },
        path,
    )


def load_checkpoint(path, model=None, map_location="cpu"):
    """Load a checkpoint.  If `model` is None, a fresh Glow is built from the
    stored config.  Returns (model, ckpt_dict)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if model is None:
        valid_keys = {f.name for f in dataclasses.fields(GlowConfig)}
        cfg = GlowConfig(**{k: v for k, v in ckpt["cfg"].items() if k in valid_keys})
        model = Glow(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
