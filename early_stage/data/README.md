# Data notes

The photos and measurements come from the public [NHTSA Vehicle Crash Test Database](https://www.nhtsa.gov/research-data/databases-and-software). This repository does not hold them. It holds only [`folds_5.csv`](folds_5.csv): the test id, model family and fold of each of the 125 development pairs, with no measurements.

## How the midterm set was built

A pair is usable when both side photos show the same vehicle from a comparable view, and the test report gives X20.

| Group | Pairs | Use |
| :-- | --: | :-- |
| Training | 100 | Fitting and image generation |
| Validation | 25 | Choices during development |
| Locked test | 30 | Not opened during development |
| Supplementary | 16 | Not training data, and not a second independent test |

No model family appears both in the development pairs and in the locked test.

## Rebuilding the development set

1. Look up each test id from `folds_5.csv` in the NHTSA database.
2. Save the left side view before the test and the left side view after it.
3. Read X20 in the test report. It is the rearward movement of the left side of the front bumper, measured from a rear reference point: the distance before the test minus the distance after it. In the reports the row is "RSOV to Left Side of Front Bumper".
4. Write one row per pair in `midterm_data.csv`:

| Column | Meaning |
| :-- | :-- |
| `id` | NHTSA test number |
| `vehicle` | Make, model and year |
| `family` | Model family, used to keep related cars in the same fold |
| `relative_before_path`, `relative_after_path` | Photo paths, relative to the folder of the CSV |
| `x20_mm` | X20 in millimetres |
| `midterm_split` | `train` or `validation` |

The list of which 25 pairs are validation is part of the private file. Without it, `median_baseline_cv.py` can still be rebuilt from `folds_5.csv` and the public reports. The other baseline scripts also check for the 100/25 split, so they need the private file.

## What stays out of the repository

Photos, generated images, measurements per vehicle, predictions per vehicle, credentials, and everything about the locked test pairs.
