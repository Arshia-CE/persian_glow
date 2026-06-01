from dataclasses import dataclass, field
from typing import Tuple
import torch


@dataclass
class GlowConfig:
    # data 
    zip_path: str = "./data/kntu_handwritten_digits_binary_65x65.zip/kntu_handwritten_digits_binary_65x65.zip"
    data_root: str = "./data"     
    image_size: int = 64          
    in_channels: int = 1          
    n_bits: int = 1               

    # architecture (assignment requires L=2, K=8) 
    L: int = 2                    # number of multi-scale levels
    K: int = 8                    # flow steps per level
    hidden_channels: int = 128    # width of the coupling network NN(.)
    lu_decompose: bool = False    # kept False: assignment asks for plain slogdet(W)

    # ---- pre-processing -------------------------------------------------
    # Flows need continuous data. We uniformly dequantize the binary pixels
    # and map [0,1] -> R with a logit transform (standard Glow practice).
    # The log-determinant of this map IS tracked, so the reported NLL/bpd is exact.
    use_logit: bool = True
    logit_alpha: float = 0.05

    # ---- optimisation ---------------------------------------------------
    batch_size: int = 64
    lr: float = 1e-4
    n_epochs: int = 20
    grad_clip: float = 50.0
    weight_decay: float = 0.0
    warmup_iters: int = 200       # linear LR warm-up (stabilises early flow training)
    val_fraction: float = 0.1
    num_workers: int = 0
    seed: int = 0

    # ---- logging / checkpoints -----------------------------------------
    log_every: int = 50           # assignment: log loss components every 50 iters
    out_dir: str = "./runs"       # checkpoints + artifacts (relative -> portable)
    ckpt_name: str = "glow_persian.pt"

    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    @property
    def n_bins(self) -> int:
        return 2 ** self.n_bits

    @property
    def data_dim(self) -> int:
        return self.in_channels * self.image_size * self.image_size

    @property
    def input_shape(self) -> Tuple[int, int, int]:
        return (self.in_channels, self.image_size, self.image_size)
