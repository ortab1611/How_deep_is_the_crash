"""Train the linear layer on one training set, or on all of them.

    python scripts/train.py outputs/train_features.npz --out outputs/models

Takes a few seconds on a normal computer. The settings are in configs/train.yaml.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from crush.grader import Grader

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("features", type=Path, help="made by extract_features.py")
parser.add_argument("--set", default=None, help="for example B_plus_C. Without it, every set that has pictures is trained")
parser.add_argument("--config", type=Path, default=Path(__file__).parents[1] / "configs/train.yaml")
parser.add_argument("--out", type=Path, default=Path("outputs/models"))
args = parser.parse_args()

config = yaml.safe_load(args.config.read_text())
data = np.load(args.features)
args.out.mkdir(parents=True, exist_ok=True)
for name, sources in config["sets"].items():
    if args.set not in (None, name):
        continue
    if not set(sources) <= set(data["source"]):
        print(f"{name}: no pictures, skipped")
        continue
    used = np.isin(data["source"], sources)
    Grader.train(data["numbers"][used], data["grade"][used], config["head"]["C"]).save(args.out / f"{name}.npz")
    print(f"{name}: trained on {used.sum()} pictures -> {args.out / name}.npz")
