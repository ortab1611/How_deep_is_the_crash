"""Grade photos with the saved models and compare the models.

    python scripts/evaluate.py outputs/validation_features.npz
    python scripts/evaluate.py --answers outputs/answers.csv

Prints macro-F1 with its 95% interval, and the difference between the sets.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from crush.grader import Grader
from crush.measures import Comparison

PAIRS = [("C", "B"), ("B+C", "B"), ("B+C", "B+B"), ("B", "A"), ("C3", "C"), ("C3", "B")]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("features", type=Path, nargs="?", help="made by extract_features.py")
parser.add_argument("--answers", type=Path, help="a table of saved answers, instead of features")
parser.add_argument("--models", type=Path, default=Path(__file__).parents[1] / "models")
parser.add_argument("--out", type=Path, help="a folder for the tables")
args = parser.parse_args()

if args.answers:
    answers = pd.read_csv(args.answers, dtype={"car_id": str})
elif args.features:
    data = np.load(args.features)
    answers = pd.concat([pd.DataFrame({
        "car_id": data["car_id"], "model": "simple", "set": file.stem.replace("_plus_", "+"), "seed": 0,
        "true_grade": data["grade"], "predicted_grade": Grader.load(file).grade(data["numbers"]),
    }) for file in sorted(args.models.glob("*.npz"))], ignore_index=True)
else:
    parser.error("give a features file or --answers")

answers["set"] = answers["set"].fillna("")
compared = Comparison(answers)
differences = pd.DataFrame([compared.difference(model, a, b) for model in answers["model"].unique()
                            for a, b in PAIRS if {(model, a), (model, b)} <= set(compared.score)])
print(compared.table.round(3).to_string(index=False))
if len(differences):
    print()
    print(differences.round(3).to_string(index=False))
if args.out:
    args.out.mkdir(parents=True, exist_ok=True)
    compared.table.to_csv(args.out / "results.csv", index=False)
    differences.to_csv(args.out / "comparisons.csv", index=False)
