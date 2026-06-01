import os
import time
import math
from typing import Dict

import torch
from tqdm import tqdm

from .config import GlowConfig
from .losses import nll_and_bpd


def _set_lr(optimizer, lr):
    for g in optimizer.param_groups:
        g["lr"] = lr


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
    t0 = time.time()

    epoch_bar = tqdm(range(cfg.n_epochs), desc="epochs", unit="ep", position=0)
    for epoch in epoch_bar:
        model.train()
        epoch_nll_sum, epoch_n = 0.0, 0

        batch_bar = tqdm(train_loader, desc=f"ep {epoch:02d}", unit="batch",
                         position=1, leave=False)
        for x, _ in batch_bar:
            x = x.to(cfg.device)

            # linear LR warm-up
            if global_step < cfg.warmup_iters:
                _set_lr(optimizer, cfg.lr * (global_step + 1) / cfg.warmup_iters)
            else:
                _set_lr(optimizer, cfg.lr)

            z_list, log_pz, logdet, diag = model(x, return_diagnostics=True)
            nll, bpd = nll_and_bpd(log_pz, logdet, cfg.data_dim)

            optimizer.zero_grad(set_to_none=True)
            nll.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            nll_v = float(nll.detach())
            running_nll = nll_v if running_nll is None else 0.98 * running_nll + 0.02 * nll_v
            epoch_nll_sum += nll_v * x.shape[0]
            epoch_n += x.shape[0]

            batch_bar.set_postfix(nll=f"{running_nll:.1f}", bpd=f"{float(bpd.detach()):.3f}")

            if global_step % cfg.log_every == 0:
                history["iter"].append(global_step)
                history["train_nll"].append(running_nll)
                history["train_bpd"].append(float(bpd.detach()))
                history["level_logpz"].append(diag["level_logpz"])
                history["level_logdet"].append(diag["level_logdet"])
                msg = (f"[ep {epoch:02d} it {global_step:05d}] "
                       f"nll(run)={running_nll:8.1f}  bpd={float(bpd.detach()):6.3f}  "
                       f"logpz/lvl={['%.0f' % v for v in diag['level_logpz']]}  "
                       f"logdet/lvl={['%.0f' % v for v in diag['level_logdet']]}")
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
    torch.save(
        {
            "model_state": model.state_dict(),
            "cfg": cfg.__dict__,
            "latent_shapes": model.latent_shapes,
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
        from .config import GlowConfig
        from .multiscale import Glow
        cfg = GlowConfig(**ckpt["cfg"])
        model = Glow(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
