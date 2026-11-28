from dataclasses import dataclass, field
from pathlib import Path
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    clinical_path: Path = PROJECT_ROOT / "clinical.txt"
    mrna_path: Path = PROJECT_ROOT / "mRNA.txt"
    output_dir: Path = PROJECT_ROOT / "gnn_mlp_results"
    genes: tuple = (
        "PLA2G4F", "CXCL14", "TEX26", "NTF3", "PDPR", "NDC80",
        "MTRNR2L6", "SH2D3C", "EBF2", "RMND5B", "AIMP2",
    )
    random_state: int = 42
    n_splits: int = 5
    batch_size: int = 32
    device: torch.device = field(
        default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    gnn_hidden: int = 32
    mlp_hidden: int = 64
    fusion_hidden: int = 64
    attention_heads: int = 8
    dropout: float = 0.3
    learning_rate: float = 3e-4
    weight_decay: float = 5e-5
    max_epochs: int = 1000
    early_stopping_patience: int = 300
    focal_gamma: float = 2.0
    label_smoothing: float = 0.05
    feature_noise: float = 0.005


CONFIG = Config()
