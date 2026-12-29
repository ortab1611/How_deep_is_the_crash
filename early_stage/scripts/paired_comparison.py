"""Paired comparison of pair features: full against after_only and before_only.

early_stage/scripts/feature_baseline.py reports each version separately. This script asks
whether the difference between two versions is larger than chance, vehicle by
vehicle. For every network (ResNet-18, DINOv2-small) and every one of the 125
development pairs it takes the out-of-fold prediction of the 5 fixed folds
(early_stage/data/folds_5.csv), exactly as feature_baseline.py computes it, and the
absolute error against x20_mm. For a version V the paired difference of one
vehicle is |error of V| - |error of full|: positive means V is worse.

The 95% interval of the mean difference comes from a bootstrap that resamples
model families (the 'family' column) with replacement, 10,000 times, seed 0.
Families, not single vehicles, because the folds keep a family together and
two cars of one family are not independent. Percentile interval.

The data is not in this repository. --out must be the private output folder of
feature_baseline.py: the cached features are read from it. Nothing is written.

    python early_stage/scripts/paired_comparison.py path/to/midterm_data.csv --out path/to/private_outputs
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from feature_baseline import REPO, evaluate, load, pair_features

NETWORKS = ("resnet18", "dinov2_small")
VARIANTS = ("after_only", "before_only")
RESAMPLES = 10_000


def family_bootstrap(diff: np.ndarray, family: np.ndarray, rng) -> tuple:
    """Mean of diff and its 95% percentile interval, resampling whole families."""
    groups = [diff[family == f] for f in np.unique(family)]
    sums = np.array([g.sum() for g in groups])
    sizes = np.array([len(g) for g in groups])
    picks = rng.integers(0, len(groups), size=(RESAMPLES, len(groups)))
    means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired comparison of pair features (see the top of this file).")
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="private output folder of feature_baseline.py")
    args = ap.parse_args()

    out = args.out.resolve()
    if out == REPO or REPO in out.parents:
        sys.exit("--out must be outside the repository: its files are private.")
    try:
        df = load(args.csv.resolve())
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"Could not read the data: {e}")
    if "family" not in df.columns or df["family"].isna().any():
        sys.exit("Every row needs a value in the 'family' column.")
    for name in NETWORKS:
        if not (out / f"features_{name}.npz").exists():
            sys.exit(f"No cached features in {out}: run early_stage/scripts/feature_baseline.py with this --out first.")

    y = df["x20_mm"].to_numpy(dtype=float)
    family = df["family"].astype(str).str.strip().to_numpy()
    rng = np.random.default_rng(0)

    print(f"{len(df)} development pairs, out-of-fold predictions of the 5 fixed folds, {len(np.unique(family))} families")
    print("network      | version     | MAE   | minus full: mean | 95% interval     | vehicles worse / better")
    for name in NETWORKS:
        try:
            err = {p: np.abs(evaluate(pair_features(name, df, out, p), df)["cv_pred"] - y) for p in ("full", *VARIANTS)}
        except ValueError as e:
            sys.exit(str(e))
        print(f"{name:<12} | full        | {err['full'].mean():5.1f} |", " " * 16, "|", " " * 16, "|")
        for v in VARIANTS:
            diff = err[v] - err["full"]
            mean, low, high = family_bootstrap(diff, family, rng)
            print(
                f"{name:<12} | {v:<11} | {err[v].mean():5.1f} | {mean:+16.1f} | [{low:+6.1f}, {high:+6.1f}] | "
                f"{int((diff > 0).sum()):3d} / {int((diff < 0).sum()):3d}"
            )
    print(
        "(mm; MAE over all 125 pairs at once; minus full > 0 means the version is worse than the full pair; the interval resamples families, "
        f"{RESAMPLES} times, seed 0)"
    )


if __name__ == "__main__":
    main()
