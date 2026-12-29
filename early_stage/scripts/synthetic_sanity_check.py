"""Sanity check: does the frozen DINOv2-small + ridge baseline react to the synthetic intermediates?

The synthetic images show one vehicle at crush levels t = 0.25, 0.5, 0.75 and 1,
made in two ways: warp only, and warp + GenAI. If they look like a growing crush
to the model, its X20 prediction should rise with t. The question is whether it
rises, and whether it rises more for the GenAI images than for the warp-only ones.

Nothing is trained on synthetic images. For each vehicle the ridge head of
early_stage/scripts/feature_baseline.py is fitted on the REAL pairs of the other folds
(early_stage/data/folds_5.csv), so the model never saw that vehicle. A synthetic image S of
vehicle i is scored as the pair [before_i, S, S - before_i]. t = 0 is the real
before photo in the place of S, and the real after photo is scored for reference.

Expected file names in the images folder (ids are taken from the names):
    <id>_t025_warp.jpg  <id>_t050_warp.jpg  <id>_t075_warp.jpg  <id>_t100_warp.jpg
    and the same with _genai.jpg

The data is not in this repository. --out must be the private output folder of
feature_baseline.py (it holds the cached real features) and gets
synthetic_sanity.csv with per-vehicle values. It is private: never commit it.

    python early_stage/scripts/synthetic_sanity_check.py path/to/midterm_data.csv --images path/to/g07_images --out path/to/private_outputs
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from feature_baseline import REPO, encode, load, pair_features

MODEL = "dinov2_small"
KINDS = ("warp", "genai")
LEVELS = {"t025": 0.25, "t050": 0.5, "t075": 0.75, "t100": 1.0}
NAME = re.compile(r"^(?P<id>.+)_(?P<level>t025|t050|t075|t100)_(?P<kind>warp|genai)\.jpe?g$", re.IGNORECASE)


def find_images(folder: Path) -> dict:
    """{id: {(kind, t): path}} for every vehicle that has all 8 synthetic images."""
    found = {}
    for path in sorted(folder.rglob("*")):
        # Zips made on a Mac carry hidden copies (__MACOSX/._name.jpg) that are not images.
        if "__MACOSX" in path.parts or path.name.startswith(".") or not path.is_file():
            continue
        m = NAME.match(path.name)
        if not m:
            continue
        key = (m["kind"].lower(), LEVELS[m["level"].lower()])
        files = found.setdefault(m["id"], {})
        if key in files:
            raise ValueError(f"two files for the same image: {files[key]} and {path}")
        files[key] = path
    wanted = {(k, t) for k in KINDS for t in LEVELS.values()}
    complete = {i: files for i, files in found.items() if set(files) == wanted}
    for i in sorted(set(found) - set(complete)):
        print(f"skipped {i}: {len(found[i])} of {len(wanted)} synthetic images found")
    return complete


def fit_head(x: np.ndarray, y: np.ndarray, rows: np.ndarray):
    """The head of feature_baseline.py: StandardScaler + RidgeCV with the same alphas."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from feature_baseline import ALPHAS

    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(x[rows], y[rows])


def spearman(a, b) -> float:
    """Spearman rho; nan when one side does not vary."""
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def sign_test(diff) -> float:
    """Two-sided sign test on paired differences; zeros are dropped."""
    from math import comb

    pos, neg = int((diff > 0).sum()), int((diff < 0).sum())
    n, k = pos + neg, min(pos, neg)
    if n == 0:
        return float("nan")
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def score(df: pd.DataFrame, images: dict, out: Path) -> pd.DataFrame:
    """One row per vehicle, kind and t, with the prediction of the model that never saw the vehicle."""
    x_real = pair_features(MODEL, df, out)
    width = x_real.shape[1] // 3
    before_real, after_real = x_real[:, :width], x_real[:, width : 2 * width]
    y = df["x20_mm"].to_numpy(dtype=float)
    fold = df["fold"].to_numpy()
    row_of = {i: n for n, i in enumerate(df["id"])}

    ids = sorted(images)
    keys = [(k, t) for k in KINDS for t in sorted(LEVELS.values())]
    synthetic = encode(MODEL, [images[i][key] for i in ids for key in keys]).astype(np.float64)
    synthetic = synthetic.reshape(len(ids), len(keys), width)

    heads, rows = {}, []
    for n, i in enumerate(ids):
        r = row_of[i]
        k = int(fold[r])
        if k not in heads:
            heads[k] = fit_head(x_real, y, fold != k)
        b = before_real[r]

        def predict(s):
            return float(heads[k].predict(np.concatenate([b, s, s - b])[None, :])[0])

        base = {"id": i, "x20_mm": y[r], "real_pair_pred": predict(after_real[r])}
        at_zero = predict(b)
        for kind in KINDS:
            rows.append({**base, "kind": kind, "t": 0.0, "prediction": at_zero})
        for j, (kind, t) in enumerate(keys):
            rows.append({**base, "kind": kind, "t": t, "prediction": predict(synthetic[n, j])})
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame) -> list:
    """The aggregate lines to print: no per-vehicle values."""
    n = scores["id"].nunique()
    levels = sorted(scores["t"].unique())
    lines = [f"vehicles: {n} (training pairs, each scored by the model of the folds that exclude it)", ""]
    lines.append("kind  | " + " | ".join(f"t={t:<4g}" for t in levels) + " | mean rho | rho > 0 | slope | MAE at t=1")
    at_one = {}
    for kind in KINDS:
        part = scores[scores["kind"] == kind]
        means = part.groupby("t")["prediction"].mean()
        rhos = pd.Series({i: spearman(g["t"], g["prediction"]) for i, g in part.groupby("id")})
        target = part["t"] * part["x20_mm"]
        slope = float(np.polyfit(target, part["prediction"], 1)[0])
        last = part[part["t"] == 1.0].set_index("id")
        at_one[kind] = last["prediction"]
        mae = float((last["prediction"] - last["x20_mm"]).abs().mean())
        lines.append(
            f"{kind:<5} | "
            + " | ".join(f"{means[t]:6.1f}" for t in levels)
            + f" | {np.nanmean(rhos):8.2f} | {int((rhos > 0).sum()):2d} / {n} | {slope:5.2f} | {mae:10.1f}"
        )
    diff = at_one["genai"] - at_one["warp"]
    real = scores.drop_duplicates("id")
    lines += [
        "",
        "(mean prediction in mm per crush level t; rho = Spearman between t and the prediction, per vehicle, t = 0 included;",
        " slope = least-squares slope of the prediction against t * X20 over all vehicles and levels; MAE at t=1 is against the real X20)",
        f"genai minus warp at t=1: mean {diff.mean():+.1f} mm, genai higher in {int((diff > 0).sum())} / {n} vehicles "
        f"(two-sided sign test p = {sign_test(diff):.3f})",
        f"real pairs of the same vehicles, for reference: mean prediction {real['real_pair_pred'].mean():.1f} mm, "
        f"mean X20 {real['x20_mm'].mean():.1f} mm, MAE {(real['real_pair_pred'] - real['x20_mm']).abs().mean():.1f} mm",
    ]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Sanity check of the synthetic intermediates (see the top of this file).")
    ap.add_argument("csv", type=Path)
    ap.add_argument("--images", type=Path, required=True, help="folder with the unzipped synthetic images")
    ap.add_argument("--out", type=Path, required=True, help="private output folder of feature_baseline.py")
    args = ap.parse_args()

    out, folder = args.out.resolve(), args.images.resolve()
    for name, path in (("--out", out), ("--images", folder)):
        if path == REPO or REPO in path.parents:
            sys.exit(f"{name} must be outside the repository: its files are private.")
    if not folder.is_dir():
        sys.exit(f"--images is not a folder: {folder}")
    try:
        df = load(args.csv.resolve())
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"Could not read the data: {e}")

    try:
        images = find_images(folder)
    except ValueError as e:
        sys.exit(str(e))
    if not images:
        sys.exit(f"No vehicle with all 8 synthetic images in {folder} (expected names like <id>_t025_warp.jpg).")
    split_of = dict(zip(df["id"], df["split"]))
    wrong = [i for i in images if split_of.get(i) != "train"]
    if wrong:
        sys.exit(f"These ids are not training pairs in the manifest: {sorted(wrong)}")
    out.mkdir(parents=True, exist_ok=True)

    import torch

    torch.manual_seed(0)
    np.random.seed(0)

    try:
        scores = score(df, images, out)
    except ValueError as e:
        sys.exit(str(e))
    print("\n".join(summarise(scores)))
    scores.round(1).to_csv(out / "synthetic_sanity.csv", index=False)
    print(f"written to {out}: synthetic_sanity.csv")


if __name__ == "__main__":
    main()
