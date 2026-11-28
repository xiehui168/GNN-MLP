from gnn_mlp.config import CONFIG
from gnn_mlp.pipeline import run


if __name__ == "__main__":
    print(f"Using device: {CONFIG.device}")
    run(CONFIG)
