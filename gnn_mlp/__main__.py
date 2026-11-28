from .config import CONFIG
from .pipeline import run


if __name__ == "__main__":
    print(f"Using device: {CONFIG.device}")
    run(CONFIG)
