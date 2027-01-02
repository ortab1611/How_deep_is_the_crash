"""Turn every picture into 384 numbers with DINOv2-small.

    python scripts/extract_features.py data/train/train.csv --out outputs/train_features.npz

The table needs the columns file, car_id and grade, and for training also source (A, B, B2, C
or C3). The pictures are in the same folder.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from crush.backbone import Backbone

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("table", type=Path)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

table = pd.read_csv(args.table, dtype=str)
files = [args.table.parent / name for name in table["file"]]
lost = [str(file) for file in files if not file.exists()]
if lost:
    raise SystemExit(f"{len(lost)} pictures were not found, for example {lost[0]}")

numbers = Backbone().describe(files)
args.out.parent.mkdir(parents=True, exist_ok=True)
columns = table.rename(columns={"file": "picture"})      # savez keeps the word "file" for itself
np.savez(args.out, numbers=numbers, **{name: columns[name].to_numpy(dtype=str) for name in columns})
print(f"{len(table)} pictures -> {args.out}")
