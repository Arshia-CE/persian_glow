# Glow on Persian Digits 

A from-scratch, modular PyTorch implementation of **Glow** (Kingma & Dhariwal, 2018) trained on the KNTU binary Persian-digit dataset. No `nflows` or other
pre-built flow layers are used — ActNorm, the invertible 1×1 convolution, the
affine coupling layer, squeeze/split and the multi-scale stacking are all
implemented here.

## Layout

```
glow_persian/
├── Glow_Persian_Digits.ipynb   # orchestration notebook (imports the package, makes the artifacts)
├── run.py                      # headless CLI: train + save all artifacts/checkpoint
├── requirements.txt
├── runs/                       # checkpoint + artifact PNGs land here
└── glow/                       # the actual implementation
    ├── config.py               # GlowConfig — every hyper-parameter
    ├── data.py                 # dataset + loaders + dequantise/logit preprocessing (log-det aware)
    ├── layers.py               # Task 1: ActNorm, InvConv1x1, AffineCoupling, CouplingNet
    ├── multiscale.py           # Task 2: squeeze/split, FlowStep, Glow (forward/inverse/sample)
    ├── losses.py               # Gaussian prior log-prob, NLL → bits/dim
    ├── train.py                # Task 3: transparent training loop + checkpointing
    └── viz.py                  # Task 3: optimisation curve, latent walk, sample grid
```

## How each task is covered

- **Task 1 — Core flow layers** → `glow/layers.py`
  - `ActNorm`: channel-wise affine with data-dependent init (`t = -μ_c`,
    `s = 1/(σ_c+ε)`), parameterised as `s = exp(logs)` so the layer is always
    invertible; `logdet = H·W·Σ logs`.
  - `InvConv1x1`: orthogonal-initialised `W`, exact
    `logdet = H·W·slogdet(W)`, inverse via `W⁻¹`.
  - `AffineCoupling`: channel split, identity branch + affine branch
    `y_b = x_b·exp(s) + t`; `logdet = Σ s`. The conditioning network `NN(·)` is a
    3-conv residual CNN (Conv → GroupNorm → ReLU) whose **final conv is
    zero-initialised**, so every coupling starts as the identity (the key trick
    for stable flow training).
- **Task 2 — Multi-scale integration** → `glow/multiscale.py`
  - `squeeze`/`unsqueeze` via explicit permute+reshape (preserves local pixel
    correlations; a naive `.reshape` would scramble them).
  - `Split` factors out half the channels as `z_i ~ N(0,I)` and adds its prior
    log-prob immediately; the other half continues up the pyramid.
  - `Glow.forward(x)` returns the latent list, total prior log-prob and total
    log-det; `Glow.inverse(z_list)` / `Glow.sample(n)` run the cascade backwards.
- **Task 3 — Transparent training & plots** → `glow/train.py`, `glow/viz.py`
  - Logs per-level `log p_Z(z_i)` and per-level log-det every 50 iterations so
    vanishing-gradient / collapsing-prior pathologies are visible.
  - Tracks running train NLL and per-epoch validation NLL.
  - Produces the three required artifacts — optimisation curve, 8×8 sample grid,
    and 10-step latent interpolation — and saves model weights for the live demo.

## Data note (65 → 64)

The raw digits are **65×65** and strictly binary. Glow's squeeze halves the
spatial size, and with `L = 2` two clean halvings are required, so images are
resized to **64×64** (64 → 32 → 16). This also makes the total latent dimension
(2·32·32 + 8·16·16 = 4096) exactly equal to the input dimension, as a
dimension-preserving flow requires. Pixels are uniformly dequantised and passed
through a logit map; the log-determinant of this preprocessing is tracked so the
reported NLL / bits-per-dim is an *exact* density.

## Run

```bash
pip install -r requirements.txt

# headless full run (assignment config L=2, K=8):
python run.py

# fast smoke test (smaller K/width, 1 epoch):
python run.py --quick
```

By default the dataset zip is expected at the path in `GlowConfig.zip_path`; it
is extracted once into `./data`. Checkpoints and artifact PNGs are written to
`./runs`.

Or open `Glow_Persian_Digits.ipynb` and run top to bottom (set `QUICK = True`
first if you only want to verify the pipeline). Reload a checkpoint with
`glow.train.load_checkpoint(path)` and call `model.sample(64)` to generate on
the fly during the presentation.

## Experiment results

Four configurations were trained and compared. **`persian-glow-3-16-128`** produced the best visual sample quality:

| Notebook | L | K | hidden | Params | Epochs | val NLL | val BPD | Sample quality |
|---|---|---|---|---|---|---|---|---|
| **persian-glow-3-16-128** | 3 | 16 | 128 | 1.60 M | 75 | 177.4 | 0.062 | **Best — clear, diverse digit strokes** |
| persian-glow-3-16-256 | 3 | 16 | 256 | 4.77 M | 70 | — | — | Recognizable but fragmented |
| persian-glow-def-256 | 2 | 8 | 256 | 1.41 M | 100 | 168.3 | 0.059 | Low NLL but sparse/tiny shapes |
| persian-glow-3-16-512 | 3 | 16 | 512 | 15.83 M | 60 | 221.9 | 0.078 | Similar to def-256 |

BPD alone is not a reliable quality metric here — `def-256` achieved the lowest NLL but its samples at T=0.3 are sparse and fragmented, indicating the model collapsed toward a narrow region of the prior. The 3-level architecture with L=3, K=16 produces a coarse/mid/fine hierarchy that better captures the multi-scale structure of Persian handwriting. `persian-glow-3-16-128` with 1.60M parameters struck the best balance between model capacity and generalization.

## Notes on training to convergence

On a single GPU a single epoch over the ~13k digits takes a few minutes; full runs should be done on a high-end GPU (`cfg.device` is set automatically). With only a handful of iterations the loss already drops sharply (binary digits are low-entropy), but recognisable samples require the full schedule.
