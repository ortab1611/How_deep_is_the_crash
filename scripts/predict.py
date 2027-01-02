"""Grade the damage in your own photos.

    python scripts/predict.py my_photo.jpg
    python scripts/predict.py data/samples/*.jpg --model C

The photo should show the front of one car after a frontal crash.
The first run downloads DINOv2-small, about 90 MB.
"""

import argparse
from pathlib import Path

from crush import GRADES
from crush.backbone import Backbone
from crush.grader import Grader

MODELS = Path(__file__).parents[1] / "models"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("photos", type=Path, nargs="+")
parser.add_argument("--model", default="B", choices=sorted(file.stem for file in MODELS.glob("*.npz")), help="the training set of the model")
args = parser.parse_args()

grader = Grader.load(MODELS / f"{args.model}.npz")
scores = grader.scores(Backbone().describe(args.photos))
width = max(len(photo.name) for photo in args.photos)
print(f"{'photo':{width}}  grade     " + "  ".join(f"{grade:>8}" for grade in GRADES))
for photo, row in zip(args.photos, scores):
    print(f"{photo.name:{width}}  {GRADES[row.argmax()]:8}  " + "  ".join(f"{value:8.2f}" for value in row))
