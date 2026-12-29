"""Frozen-feature baselines for X20: DINOv2-small and ResNet-18 with a ridge head.

The two networks are used as they are, with no training. Each photo becomes one
feature vector (DINOv2: CLS token, 384 values; ResNet-18: 512 values after
pooling). A pair is described by [before, after, after - before], and a ridge
regression on top predicts X20 in mm. The median of the training rows is
reported next to them for comparison.

Two evaluations, the same as for the median baseline:
  * holdout: fit on the 100 'train' rows, predict the 25 'validation' rows,
  * 5 folds: the fixed family-grouped folds in early_stage/data/folds_5.csv.

The ridge strength (alpha) is chosen by RidgeCV on the training rows only.

The data is not in this repository. Pass the manifest CSV (image paths are
relative to its folder) and an output folder OUTSIDE the repository. The
output folder gets the cached features, the per-vehicle predictions (rounded
to 0.1 mm) and one plot. All of it is private: never commit it.

    python early_stage/scripts/feature_baseline.py path/to/midterm_data.csv --out path/to/private_outputs

Add --pair after_only to describe a pair by the after photo alone. It answers
one question: does the before photo help? --pair before_only uses the undamaged
before photo alone: if it scores close to the full pair, the model recognises
the car, not the crush. The evaluation is the same, the cached features are
reused, and the output files get the suffix _after_only or _before_only.

Needs torch, torchvision, transformers, scikit-learn, numpy, pandas, pillow
and matplotlib.
"""

import argparse
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FOLDS_FILE = REPO / "early_stage" / "data" / "folds_5.csv"
SPLIT_COLUMNS = ("midterm_split", "split_midterm")
MODELS = ("median", "resnet18", "dinov2_small")
SIDE = {"resnet18": 224, "dinov2_small": 448}
ALPHAS = np.logspace(-2, 4, 13)
BATCH = 16
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# What the median baseline must give on the real data (mm, rounded to 0.1).
EXPECTED_MEDIAN = {"holdout": (143.2, 208.1), "folds": (136.9, 28.3, 169.4, 32.9)}


def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"id": str})
    split_col = next((c for c in SPLIT_COLUMNS if c in df.columns), None)
    if split_col is None:
        raise ValueError(f"no split column, expected one of {SPLIT_COLUMNS}")
    df = df.rename(columns={split_col: "split"})
    missing = [c for c in ("id", "vehicle", "relative_before_path", "relative_after_path", "x20_mm") if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df["id"] = df["id"].str.strip()
    df["split"] = df["split"].str.strip().str.lower()
    if len(df) != 125:
        raise ValueError(f"expected 125 rows, found {len(df)}")
    if df["id"].duplicated().any():
        raise ValueError("the same id appears twice")
    counts = df["split"].value_counts().to_dict()
    if counts != {"train": 100, "validation": 25}:
        raise ValueError(f"expected 100 train and 25 validation rows, found {counts}")
    df["x20_mm"] = pd.to_numeric(df["x20_mm"], errors="coerce")
    if not np.isfinite(df["x20_mm"]).all():
        raise ValueError("x20_mm is not a finite number in every row")
    for col in ("relative_before_path", "relative_after_path"):
        df[col] = [csv_path.parent / str(p).strip() for p in df[col]]
        missing = [str(p) for p in df[col] if not p.is_file()]
        if missing:
            raise ValueError(f"{len(missing)} image files are missing, first: {missing[0]}")

    folds = pd.read_csv(FOLDS_FILE, dtype={"id": str})
    fold_of = dict(zip(folds["id"].str.strip(), folds["fold"].astype(int)))
    no_fold = [i for i in df["id"] if i not in fold_of]
    if no_fold:
        raise ValueError(f"id {no_fold[0]} has no fold in {FOLDS_FILE.name}")
    df["fold"] = df["id"].map(fold_of)
    return df


def prepare(path: Path, side: int):
    """RGB, longer side = side (bicubic), black padding to a square, ImageNet normalisation."""
    import torch
    from PIL import Image

    img = Image.open(path).convert("RGB")
    scale = side / max(img.size)
    w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    canvas = Image.new("RGB", (side, side))
    canvas.paste(img.resize((w, h), Image.BICUBIC), ((side - w) // 2, (side - h) // 2))
    x = torch.from_numpy(np.asarray(canvas).copy()).permute(2, 0, 1).float() / 255
    return (x - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)


def encode(model_name: str, paths: list) -> np.ndarray:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_name == "dinov2_small":
        from transformers import AutoModel

        net = AutoModel.from_pretrained("facebook/dinov2-small").eval().to(device)
        forward = lambda x: net(pixel_values=x).last_hidden_state[:, 0]  # noqa: E731
    else:
        from torchvision.models import ResNet18_Weights, resnet18

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        net = net.eval().to(device)
        forward = net
    out = []
    with torch.no_grad():
        for start in range(0, len(paths), BATCH):
            batch = torch.stack([prepare(p, SIDE[model_name]) for p in paths[start : start + BATCH]])
            out.append(forward(batch.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def pair_features(model_name: str, df: pd.DataFrame, out: Path, pair: str = "full") -> np.ndarray:
    cache = out / f"features_{model_name}.npz"
    ids = df["id"].to_numpy(dtype=str)
    if cache.exists():
        saved = np.load(cache)
        if list(saved["id"]) != list(ids):
            raise ValueError(f"{cache} was made for other rows; delete it and run again")
        before, after = saved["before"], saved["after"]
    else:
        before = encode(model_name, list(df["relative_before_path"]))
        after = encode(model_name, list(df["relative_after_path"]))
        np.savez(cache, id=ids, before=before, after=after)
    if pair == "after_only":
        return after.astype(np.float64)
    if pair == "before_only":
        return before.astype(np.float64)
    return np.concatenate([before, after, after - before], axis=1).astype(np.float64)


def predict(x, y, train, test) -> tuple:
    """Median when x is None, otherwise StandardScaler + RidgeCV fitted on the training rows."""
    if x is None:
        return np.full(int(test.sum()), np.median(y[train])), None
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(x[train], y[train])
    return model.predict(x[test]), float(model[-1].alpha_)


def mae_rmse(pred, true) -> tuple:
    err = pred - true
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))


def evaluate(x, df: pd.DataFrame) -> dict:
    y = df["x20_mm"].to_numpy(dtype=float)
    is_val = (df["split"] == "validation").to_numpy()
    fold = df["fold"].to_numpy()
    holdout_pred, alpha = predict(x, y, ~is_val, is_val)
    cv_pred, maes, rmses = np.empty(len(df)), [], []
    for k in sorted(set(fold)):
        cv_pred[fold == k], _ = predict(x, y, fold != k, fold == k)
        mae, rmse = mae_rmse(cv_pred[fold == k], y[fold == k])
        maes.append(mae)
        rmses.append(rmse)
    return {
        "holdout": mae_rmse(holdout_pred, y[is_val]),
        "folds": (statistics.mean(maes), statistics.stdev(maes), statistics.mean(rmses), statistics.stdev(rmses)),
        "fold_mae": maes,
        "fold_rmse": rmses,
        "alpha": alpha,
        "holdout_pred": holdout_pred,
        "cv_pred": cv_pred,
    }


def plot(df: pd.DataFrame, results: dict, file: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    val = df[df["split"] == "validation"]
    true = val["x20_mm"].to_numpy()
    median = float(df.loc[df["split"] == "train", "x20_mm"].median())
    top = max(true.max(), *(results[m]["holdout_pred"].max() for m in MODELS[1:])) * 1.05
    low = min(0.0, *(results[m]["holdout_pred"].min() for m in MODELS[1:]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    for ax, name, title in zip(axes, MODELS[1:], ("ResNet-18", "DINOv2-small")):
        ax.scatter(true, results[name]["holdout_pred"], s=25)
        ax.plot([low, top], [low, top], color="black", linewidth=1, label="y = x")
        ax.axhline(median, color="grey", linestyle="--", linewidth=1, label="training median")
        ax.set(title=f"{title}: 25 validation pairs", xlabel="true X20 (mm)", xlim=(low, top), ylim=(low, top))
        ax.set_aspect("equal")
    axes[0].set_ylabel("predicted X20 (mm)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(file, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen-feature baselines for X20 (see the top of this file).")
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--pair",
        choices=("full", "after_only", "before_only"),
        default="full",
        help="pair features: full = [before, after, after - before] (default), "
        "after_only = the after photo alone, before_only = the before photo alone",
    )
    args = ap.parse_args()

    out = args.out.resolve()
    if out == REPO or REPO in out.parents:
        sys.exit("--out must be outside the repository: its files are private.")
    try:
        df = load(args.csv.resolve())
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"Could not read the data: {e}")
    out.mkdir(parents=True, exist_ok=True)

    import torch

    torch.manual_seed(0)
    np.random.seed(0)

    results = {}
    for name in MODELS:
        try:
            x = None if name == "median" else pair_features(name, df, out, args.pair)
        except ValueError as e:
            sys.exit(str(e))
        results[name] = evaluate(x, df)
        if name == "median":
            got = {k: tuple(round(v, 1) for v in results[name][k]) for k in EXPECTED_MEDIAN}
            if got != EXPECTED_MEDIAN:
                sys.exit(f"Median check failed: got {got}, expected {EXPECTED_MEDIAN}. The data or the folds are different.")

    print(f"pair features: {args.pair}")
    print("model        | holdout MAE | holdout RMSE | 5-fold MAE     | 5-fold RMSE")
    for name in MODELS:
        r = results[name]
        print(
            f"{name:<12} | {r['holdout'][0]:11.1f} | {r['holdout'][1]:12.1f} | "
            f"{r['folds'][0]:6.1f} +/- {r['folds'][1]:4.1f} | {r['folds'][2]:6.1f} +/- {r['folds'][3]:4.1f}"
        )
    print("(mm; 5-fold = mean +/- sample standard deviation over the folds)")
    for name in MODELS:
        r = results[name]
        print(f"{name} per fold: MAE " + ", ".join(f"{v:.1f}" for v in r["fold_mae"]) + "; RMSE " + ", ".join(f"{v:.1f}" for v in r["fold_rmse"]))
    for name in MODELS[1:]:
        print(f"{name}: alpha chosen in the holdout fit = {results[name]['alpha']:g}")

    suffix = "" if args.pair == "full" else f"_{args.pair}"
    names = [f"val_predictions{suffix}.csv", f"cv_predictions{suffix}.csv", f"pred_vs_true{suffix}.png"]
    val = df[df["split"] == "validation"]
    pd.concat(
        pd.DataFrame({"id": val["id"], "vehicle": val["vehicle"], "model": m, "prediction": results[m]["holdout_pred"].round(1)})
        for m in MODELS
    ).to_csv(out / names[0], index=False)
    pd.concat(
        pd.DataFrame({"id": df["id"], "fold": df["fold"], "model": m, "prediction": results[m]["cv_pred"].round(1)})
        for m in MODELS
    ).to_csv(out / names[1], index=False)
    plot(df, results, out / names[2])
    print(f"written to {out}: " + ", ".join(names))


if __name__ == "__main__":
    main()
