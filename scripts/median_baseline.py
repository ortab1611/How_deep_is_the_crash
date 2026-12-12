"""Median baseline for X20 on the midterm split.

Predicts the median X20 of the training pairs for every validation pair and
reports the mean absolute error in mm. This is the number any model has to beat.

The data file is not in this repository. Pass the path to the manifest CSV,
which needs the columns x20_mm and midterm_split (train / validation).

    python scripts/median_baseline.py path/to/midterm_data.csv
"""

import csv
import math
import statistics
import sys


def load(path: str) -> tuple[list[float], list[float]]:
    train, val = [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            value = float(row["x20_mm"])
            if not math.isfinite(value):
                raise ValueError(f"line {line}: x20_mm is not a number")
            split = row["midterm_split"].strip().lower()
            if split == "train":
                train.append(value)
            elif split == "validation":
                val.append(value)
            else:
                raise ValueError(f"line {line}: unknown midterm_split {split!r}")
    return train, val


def main(path: str) -> None:
    try:
        train, val = load(path)
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"Could not read {path}: {e!r}")
    if not train or not val:
        sys.exit("Expected rows with midterm_split = train and validation.")

    median = statistics.median(train)
    mae = sum(abs(x - median) for x in val) / len(val)

    print(f"train pairs:      {len(train)}")
    print(f"validation pairs: {len(val)}")
    print(f"train median X20: {median:.1f} mm")
    print(f"validation MAE:   {mae:.1f} mm")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
