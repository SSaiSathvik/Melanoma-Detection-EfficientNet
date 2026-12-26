"""Train EfficientNet-B0 on the prepared 85/15 split without loading test images."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiment import train


if __name__ == "__main__":
    train(ROOT / "data" / "prepared", "B0", ROOT / "runs" / "B0")
