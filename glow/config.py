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

    # architecture  
    L: int = 2                    
    K: int = 8                    
    hidden_channels: int = 256    
    lu_decompose: bool = False    

    # pre-processing 
    # Flows need continuous data. We uniformly dequantize the binary pixels and map [0,1] -> R with a logit transform (standard Glow practice).
    # The log-determinant of this map IS tracked, so the reported NLL/bpd is exact.
    use_logit: bool = True
    logit_alpha: float = 0.05

    # optimisation 
    batch_size: int = 64
    lr: float = 1e-4             
    lr_min: float = 1e-5

    n_epochs: int = 60
    grad_clip: float = 50.0
    weight_decay: float = 0.0
    warmup_iters: int = 200       
    val_fraction: float = 0.1
    num_workers: int = 0
    seed: int = 0

    #  checkpoints     
    log_every: int = 50           
    out_dir: str = "./runs"       
    ckpt_name: str = "glow_persian_16_3_256.pt"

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
