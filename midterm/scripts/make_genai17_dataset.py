"""Build the private Kaggle input for notebook 06 (GenAI on 17 training cars).

Cars: the 2 pilot cars (14127, 14394) plus 15 training cars spread evenly over
the X20 range (sorted by X20, every k-th car), so the choice does not depend on
how the photos look. Training rows only (midterm_split == "train").

For each car it writes <id>_before.jpg and <id>_after.jpg resized to 1600 px
wide (the width the warp proportions were set on), and cars.json with id,
vehicle, x20_mm and length_mm. length_mm is the approximate overall vehicle
length from public specifications (about +-2%). It only sets the size of the
synthetic crush, never a label.

Usage:
    python make_genai17_dataset.py Midterm_Train_Validation_125.csv dataset_root out_dir
dataset_root is the folder that the relative_before_path / relative_after_path
columns start from. Upload out_dir as a PRIVATE Kaggle dataset and never commit
it: it holds photos and X20 labels.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PILOT = [14127, 14394]
N_EXTRA = 15
WIDTH = 1600
LENGTH_MM = {  # approximate overall length, public specifications
    14127: 5072, 14394: 4880, 10712: 4295, 9047: 4657, 7857: 4624, 10921: 4495,
    8949: 4552, 7504: 4370, 10737: 4862, 8495: 4240, 9065: 4640, 6978: 4849,
    14427: 5410, 7720: 4570, 7460: 5151, 7573: 4780, 15299: 6756,
}


def main(csv_path, root, out_dir):
    root, out = Path(root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    train = df[df["midterm_split"] == "train"]
    rest = train[~train["id"].isin(PILOT)].sort_values("x20_mm").reset_index(drop=True)
    picks = rest.loc[np.round(np.linspace(0, len(rest) - 1, N_EXTRA)).astype(int)]
    chosen = pd.concat([train[train["id"].isin(PILOT)], picks])
    cars = []
    for _, r in chosen.iterrows():
        for kind, rel in (("before", r["relative_before_path"]), ("after", r["relative_after_path"])):
            im = cv2.imread(str(root / rel))
            h, w = im.shape[:2]
            interp = cv2.INTER_AREA if w > WIDTH else cv2.INTER_CUBIC
            im = cv2.resize(im, (WIDTH, round(h * WIDTH / w)), interpolation=interp)
            cv2.imwrite(str(out / f"{r['id']}_{kind}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cars.append({"id": str(r["id"]), "vehicle": r["vehicle"], "x20_mm": float(r["x20_mm"]),
                     "length_mm": LENGTH_MM[int(r["id"])]})
    (out / "cars.json").write_text(json.dumps(cars, indent=1))
    print(len(cars), "cars written to", out)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
