"""Check prediction wiring on two generated color patches, with no patient data."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment import predict, tf, np


def run(model):
    with TemporaryDirectory() as tmp:
        for name, rgb in [("gray", [128, 128, 128]), ("tan", [195, 143, 107])]:
            pixels = np.broadcast_to(np.array(rgb, dtype="uint8"), (240, 240, 3))
            path = Path(tmp) / (name + ".png")
            tf.keras.utils.save_img(path, pixels, scale=False)
            print(f"Synthetic {name} patch | ", end="")
            predict(model, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    run(tf.keras.models.load_model(args.checkpoint, compile=False))
