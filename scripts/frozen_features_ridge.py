"""Frozen-feature baselines for X20: ResNet-18 and DINOv2 with a ridge head.

A pretrained image encoder is used as it is, with no training. Each photo is
resized to 448 x 672 (most photos are 3:2; the 4:3 ones are stretched a little)
and turned into one feature vector. A pair is described
by [before, after, after - before], and a ridge regression on top predicts X20
in mm. This is the model baseline that the median baseline is compared with.

Two evaluations, the same as for the median baseline:
  * the 100 -> 25 split (column midterm_split),
  * the 5 family-grouped folds in data/folds_5.csv.

The ridge strength is chosen on training pairs only, by leaving out one fold
of data/folds_5.csv at a time, so a family is never on both sides.

The data is not in this repository. Pass the folder that holds
midterm_data.csv and the images. Features are cached in --cache so the
encoders run once; delete the cache if the photos change. --predictions writes
one row per method, vehicle and evaluation (a validation vehicle appears twice:
once for the 100 -> 25 split and once for its fold). It has no labels, but
write it outside the repository.

    python scripts/frozen_features_ridge.py path/to/package \
        [--cache DIR] [--predictions FILE.csv] [--folds data/folds_5.csv]

Needs torch, timm, pillow, numpy and scikit-learn.
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_FOLDS = Path(__file__).resolve().parent.parent / "data" / "folds_5.csv"
ENCODERS = {
    "resnet18": "resnet18.tv_in1k",
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
}
SIZE = (448, 672)  # height, width: multiples of 14 (DINOv2 patch) and 32 (ResNet)
ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_rows(package: Path, folds_path: Path) -> list[dict]:
    with open(folds_path, encoding="utf-8", newline="") as f:
        fold_of = {r["id"]: int(r["fold"]) for r in csv.DictReader(f)}
    rows = []
    with open(package / "midterm_data.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            i = r["id"].strip()
            y = float(r["x20_mm"])
            if not math.isfinite(y):
                raise ValueError(f"id {i}: x20_mm is not a number")
            if i not in fold_of:
                raise ValueError(f"id {i} has no fold")
            split = r["midterm_split"].strip()
            if split not in ("train", "validation"):
                raise ValueError(f"id {i}: unknown midterm_split {split!r}")
            rows.append(
                {
                    "id": i,
                    "y": y,
                    "fold": fold_of[i],
                    "split": split,
                    "before": package / r["relative_before_path"].strip(),
                    "after": package / r["relative_after_path"].strip(),
                }
            )
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("the same id appears twice in the data")
    if len(rows) != len(fold_of):
        raise ValueError(f"{len(rows)} pairs in the data, {len(fold_of)} in the folds file")
    return rows


def encode(name: str, paths: list[Path]) -> np.ndarray:
    import timm
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    kwargs = {"img_size": SIZE} if name.startswith("dinov2") else {}
    model = timm.create_model(ENCODERS[name], pretrained=True, num_classes=0, **kwargs).eval().to(device)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    out = []
    with torch.no_grad():
        for p in paths:
            img = Image.open(p).convert("RGB").resize((SIZE[1], SIZE[0]), Image.BICUBIC)
            x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255
            x = ((x - mean) / std).unsqueeze(0).to(device)
            out.append(model(x).squeeze(0).float().cpu().numpy())
    return np.stack(out)


def pair_features(name: str, rows: list[dict], cache: "Path | None") -> np.ndarray:
    ids = np.array([r["id"] for r in rows])
    file = cache / f"{name}_{SIZE[0]}x{SIZE[1]}.npz" if cache else None
    if file and file.exists():
        saved = np.load(file)
        if list(saved["ids"]) == list(ids):
            return saved["x"].astype(np.float64)
    before = encode(name, [r["before"] for r in rows])
    after = encode(name, [r["after"] for r in rows])
    x = np.concatenate([before, after, after - before], axis=1)
    if file:
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(file, ids=ids, x=x)
    return x.astype(np.float64)


def fit_predict(x, y, folds, train, test) -> tuple[np.ndarray, float]:
    """Choose alpha inside the training pairs (leave one fold out), then refit."""
    inner = sorted(set(folds[train]))
    best_alpha, best_mae = ALPHAS[0], math.inf
    for alpha in ALPHAS:
        errors = []
        for k in inner:
            fit, held = train[folds[train] != k], train[folds[train] == k]
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[fit], y[fit])
            errors.extend(np.abs(model.predict(x[held]) - y[held]))
        mae = float(np.mean(errors))
        if mae < best_mae:
            best_alpha, best_mae = alpha, mae
    model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha)).fit(x[train], y[train])
    return model.predict(x[test]), best_alpha


def scores(pred, true) -> tuple[float, float]:
    err = pred - true
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("package", type=Path)
    ap.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--predictions", type=Path)
    args = ap.parse_args()

    try:
        rows = load_rows(args.package, args.folds)
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"Could not read the data: {e!r}")
    y = np.array([r["y"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    is_val = np.array([r["split"] == "validation" for r in rows])
    idx = np.arange(len(rows))
    print(f"pairs: {len(rows)}")

    table = []  # (method, id, held out as, prediction)
    for name in [None, *ENCODERS]:
        label = name or "median"
        x = pair_features(name, rows, args.cache) if name else None

        def run(train, test):
            if name is None:
                return np.full(len(test), np.median(y[train])), None
            return fit_predict(x, y, folds, train, test)

        pred, alpha = run(idx[~is_val], idx[is_val])
        mae, rmse = scores(pred, y[is_val])
        note = f", alpha {alpha:g}" if alpha else ""
        print(f"\n{label}\n  100 -> 25: MAE {mae:.1f} mm, RMSE {rmse:.1f} mm{note}")
        table += [(label, rows[i]["id"], "validation", p) for i, p in zip(idx[is_val], pred)]

        maes, rmses = [], []
        for k in sorted(set(folds)):
            pred, alpha = run(idx[folds != k], idx[folds == k])
            mae, rmse = scores(pred, y[folds == k])
            maes.append(mae)
            rmses.append(rmse)
            note = f", alpha {alpha:g}" if alpha else ""
            print(f"  fold {k}: MAE {mae:.1f} mm, RMSE {rmse:.1f} mm{note}")
            table += [(label, rows[i]["id"], f"fold {k}", p) for i, p in zip(idx[folds == k], pred)]
        print(
            f"  5 folds:   MAE {statistics.mean(maes):.1f} +/- {statistics.stdev(maes):.1f} mm, "
            f"RMSE {statistics.mean(rmses):.1f} +/- {statistics.stdev(rmses):.1f} mm"
        )

    if args.predictions:
        with open(args.predictions, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "id", "held_out_as", "predicted_x20_mm"])
            w.writerows((m, i, h, f"{p:.1f}") for m, i, h, p in table)
        print(f"\npredictions written to {args.predictions}")


if __name__ == "__main__":
    main()
