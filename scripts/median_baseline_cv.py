"""Median baseline for X20 with 5-fold cross-validation by model family.

The 100/25 split gives one number from only 25 pairs, which can be lucky or
unlucky. Here all development pairs are split into 5 folds. Each fold is the
validation set once, the median comes from the other four, and we report the
MAE and RMSE of every fold plus their mean and spread.

Pairs of the same model family always stay in the same fold (GroupKFold), so a
model is never checked on a vehicle family it has already seen.

The data file is not in this repository. Pass the path to the manifest CSV,
which needs the columns x20_mm and family. Needs scikit-learn.

    python scripts/median_baseline_cv.py path/to/midterm_data.csv
"""

import csv
import math
import statistics
import sys

from sklearn.model_selection import GroupKFold

N_FOLDS = 5


def load(path: str) -> tuple[list[float], list[str]]:
    values, families = [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            value = float(row["x20_mm"])
            family = row["family"].strip()
            if not math.isfinite(value):
                raise ValueError(f"line {line}: x20_mm is not a number")
            if not family:
                raise ValueError(f"line {line}: family is empty")
            values.append(value)
            families.append(family)
    return values, families


def main(path: str) -> None:
    try:
        values, families = load(path)
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as e:
        sys.exit(f"Could not read {path}: {e!r}")
    if len(set(families)) < N_FOLDS:
        sys.exit(f"Need at least {N_FOLDS} model families.")

    maes, rmses = [], []
    folds = GroupKFold(n_splits=N_FOLDS).split(values, groups=families)
    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        median = statistics.median(values[i] for i in train_idx)
        errors = [abs(values[i] - median) for i in val_idx]
        mae = sum(errors) / len(errors)
        rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
        maes.append(mae)
        rmses.append(rmse)
        print(
            f"fold {fold}: {len(train_idx)} train, {len(val_idx)} validation, "
            f"median {median:.1f} mm, MAE {mae:.1f} mm, RMSE {rmse:.1f} mm"
        )

    print(f"pairs: {len(values)}, families: {len(set(families))}")
    print(f"MAE:  {statistics.mean(maes):.1f} +/- {statistics.stdev(maes):.1f} mm")
    print(f"RMSE: {statistics.mean(rmses):.1f} +/- {statistics.stdev(rmses):.1f} mm")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
