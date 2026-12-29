"""Median baseline for X20 with 5-fold cross-validation by model family.

The 100/25 split gives one number from only 25 pairs, which can be lucky or
unlucky. Here all development pairs are split into 5 folds. Each fold is the
validation set once, the median comes from the other four, and we report the
MAE and RMSE of every fold plus their mean and spread.

Pairs of the same model family always stay in the same fold, so a model is
never checked on a vehicle family it has already seen. The folds are read from
early_stage/data/folds_5.csv (made by early_stage/scripts/make_folds.py), so every script and every
machine uses exactly the same folds.

The data file is not in this repository. Pass the path to the manifest CSV,
which needs the columns id and x20_mm.

    python early_stage/scripts/median_baseline_cv.py path/to/midterm_data.csv [early_stage/data/folds_5.csv]
"""

import csv
import math
import statistics
import sys
from pathlib import Path

DEFAULT_FOLDS = Path(__file__).resolve().parents[2] / "early_stage" / "data" / "folds_5.csv"


def load(path: str, folds_path: str) -> tuple[list[float], list[str], list[int]]:
    with open(folds_path, encoding="utf-8", newline="") as f:
        fold_of = {r["id"]: (r["family"], int(r["fold"])) for r in csv.DictReader(f)}
    values, families, folds = [], [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            value = float(row["x20_mm"])
            if not math.isfinite(value):
                raise ValueError(f"line {line}: x20_mm is not a number")
            if row["id"].strip() not in fold_of:
                raise ValueError(f"line {line}: id {row['id']} has no fold")
            family, fold = fold_of[row["id"].strip()]
            values.append(value)
            families.append(family)
            folds.append(fold)
    if len(values) != len(fold_of):
        raise ValueError(f"{len(values)} pairs in the data, {len(fold_of)} in the folds file")
    return values, families, folds


def main(path: str, folds_path: str) -> None:
    try:
        values, families, fold_ids = load(path, folds_path)
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as e:
        sys.exit(f"Could not read {path}: {e!r}")

    maes, rmses = [], []
    for fold in sorted(set(fold_ids)):
        train_idx = [i for i, k in enumerate(fold_ids) if k != fold]
        val_idx = [i for i, k in enumerate(fold_ids) if k == fold]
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
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else str(DEFAULT_FOLDS))
