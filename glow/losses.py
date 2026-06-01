import math
import torch


def gaussian_logp(z: torch.Tensor) -> torch.Tensor:
    """Standard normal N(0,I) log-density, summed over all non-batch dims.
    Returns a tensor of shape [B].

        log p(z) = -0.5 * ( D*log(2*pi) + sum_j z_j^2 )
    """
    B = z.shape[0]
    D = z[0].numel()
    flat = z.reshape(B, -1)
    return -0.5 * (D * math.log(2 * math.pi) + flat.pow(2).sum(dim=1))


def nll_and_bpd(log_pz: torch.Tensor,
                logdet: torch.Tensor,
                data_dim: int):
    """
    log_pz : [B] total prior log-prob (sum over levels)
    logdet : [B] total forward log-determinant (sum over layers + preprocessing)
    Returns (nll_scalar, bits_per_dim_scalar).
    """
    log_px = log_pz + logdet                  # change-of-variables, per sample
    nll = -log_px.mean()                      # nats per image
    bpd = nll / (data_dim * math.log(2.0))    # bits per dimension
    return nll, bpd
