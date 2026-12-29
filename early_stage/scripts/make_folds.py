"""Fix the 5 cross-validation folds once, in a file, so every script uses the same ones.

scikit-learn's GroupKFold has changed how it assigns groups to folds between
versions, so the same code gave different folds (and different numbers) on
different machines. This script assigns the folds itself, with a rule that
does not depend on any library version, and writes them to early_stage/data/folds_5.csv.

Rule: model families are sorted by size (largest first, then by name), and each
family goes to the fold that has the fewest pairs so far (the lowest fold
number on a tie). A family never spans two folds. Only the 125 development
pairs are used; the locked test pairs are not in the input.

The output has only id, family and fold, no labels, so it is committed.

    python early_stage/scripts/make_folds.py path/to/midterm_data.csv early_stage/data/folds_5.csv
"""

import csv
import sys
from collections import Counter

N_FOLDS = 5


def main(src: str, dst: str) -> None:
    with open(src, encoding="utf-8-sig", newline="") as f:
        rows = [(r["id"].strip(), r["family"].strip()) for r in csv.DictReader(f)]
    if not rows or any(not i or not fam for i, fam in rows):
        sys.exit("Every row needs an id and a family.")
    sizes = Counter(fam for _, fam in rows)
    fold_of, load = {}, [0] * N_FOLDS
    for fam in sorted(sizes, key=lambda fam: (-sizes[fam], fam)):
        k = min(range(N_FOLDS), key=lambda j: (load[j], j))
        fold_of[fam] = k + 1
        load[k] += sizes[fam]
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "family", "fold"])
        for i, fam in sorted(rows, key=lambda r: int(r[0])):
            w.writerow([i, fam, fold_of[fam]])
    print(f"{len(rows)} pairs, {len(sizes)} families, pairs per fold: {load}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
