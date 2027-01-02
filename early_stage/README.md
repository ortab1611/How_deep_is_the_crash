# Early stage: X20 from a before-and-after pair

This folder holds the work from before the topic changed: the first question, as it stood at the midterm presentation (21.12.2026), and the first tests of the new idea. It is kept as a record. The current work is in the [main README](../README.md). The [midterm slides](../slides/midterm-presentation.pdf) tell the same story in 17 slides.

<p align="center"><img src="assets/crush-banner.svg" alt="A schematic of a vehicle before and after a crash test, with the front bumper marked" width="720"></p>

## In short

- **Question.** Can AI-generated intermediate damage improve a model that estimates X20, in millimetres, from two side photos of the same car?
- **What we built.** A checked set of crash-test pairs, a median baseline, two pretrained image models used without training (DINOv2-small and ResNet-18), and a way to generate partial crush: a geometric warp, then a diffusion model that repaints the front.
- **What we found.** DINOv2 beat the median guess (98.2 against 136.9 mm over 5 folds). But a model that saw only the *before* photo, with no damage in it, did about as well (93.5 mm). So these baselines give no evidence that they read the damage ([results](results/baselines.md)).
- **What we did not do.** Variants A, B, C-warp and C-GenAI were planned but never trained. The 30 locked test pairs were not used.
- **Why we moved on.** In the midterm feedback we were asked to start from a real use: someone photographs a damaged car with a phone and reports it to an insurer. Laboratory side views and millimetre precision do not fit that use.

## What is in this folder

| Folder | Contents |
| :-- | :-- |
| [docs/experiment-plan.md](docs/experiment-plan.md) | The plan at the midterm |
| [notebooks/](notebooks/README.md) | Data exploration, error analysis, and generation pilots 01 to 07, including the ones that failed |
| [scripts/](scripts/) | Folds, baselines, paired comparison, and the warp |
| [results/](results/README.md) | Baseline numbers and the synthetic-image check |
| [data/](data/README.md) | How the photo pairs were built, and the fixed folds |
| [../slides/](../slides/README.md) | The proposal and the midterm presentation, now together with the final one |
| [street_scene_pilots/](street_scene_pilots/README.md) | Notebooks 08 to 11: the first tests of putting a crash-test car in a street scene. They led to the current question |

## Running the baselines

Install the packages from the main [README](../README.md#run-it) and prepare the private CSV described in the [data notes](data/README.md). Run from the root of the repository, in this order:

```bash
python early_stage/scripts/median_baseline.py path/to/midterm_data.csv
python early_stage/scripts/median_baseline_cv.py path/to/midterm_data.csv
python early_stage/scripts/feature_baseline.py path/to/midterm_data.csv --out path/to/private_outputs
python early_stage/scripts/feature_baseline.py path/to/midterm_data.csv --out path/to/private_outputs --pair after_only
python early_stage/scripts/feature_baseline.py path/to/midterm_data.csv --out path/to/private_outputs --pair before_only
python early_stage/scripts/paired_comparison.py path/to/midterm_data.csv --out path/to/private_outputs
```

| Script | Expected result (MAE) |
| :-- | :-- |
| `median_baseline.py` | 143.2 mm on the 25 validation pairs |
| `median_baseline_cv.py` | 136.9 ± 28.3 mm over 5 folds |
| `feature_baseline.py` | DINOv2-small 98.2 ± 9.6 mm, ResNet-18 103.3 ± 10.6 mm over 5 folds |

The output folder must be outside the repository, because it holds per-vehicle values.

---

The rest of this page is the project README as it was at the midterm. Its open tasks belong to the old plan.

## From a photo pair to millimetres

Put two side-view photos of the **same vehicle** side by side: one before a controlled frontal crash test and one after. We estimate **X20**, the change in distance from a rear reference point to the left side of the front bumper. It's a specific bumper measurement, not the maximum crush depth, a damage grade, or an estimate of speed.

> **A real example:** In NHTSA test **14127**, the distance for a Ford Maverick went from **5,040 mm** to **4,829 mm**. The difference is **211 mm**. That's a measurement from the report, not a prediction. See appendix A2 in the [proposal](../slides/project-proposal.pdf).

## The experiment: what do the extra images teach?

| Variant | What goes into training | What it teaches |
| :-- | :-- | :-- |
| **A / Real only** | Original before-and-after pairs | The report's X20 value in mm |
| **B / Change the scene** | Real pairs + lighting and background edits | The same X20, if the edit leaves the vehicle geometry intact |
| **C / Change the crush** | Real pairs + intermediate crush states, in two versions: **C-warp** (geometric shortening only) and **C-GenAI** (the same shortening, with the damage repainted by diffusion) | Millimetres from real pairs; **which state is more crushed** from generated images |

A generated state can be more crushed than another without us knowing the difference in millimetres. We use the **order**, not invented measurements. The core question is whether the GenAI version of C helps more than the warp-only version: both have the same shape and the same order, so any difference comes from the generated damage. The planned comparison keeps the same DINOv2 backbone across all four variants and checks mean absolute error on the same real vehicles. A fixed guess based on the training-set median is the sanity check.

## The data

| Development | Locked primary test | Supplementary evaluation | Total |
| :--: | :--: | :--: | :--: |
| **125** pairs | **30** pairs | **16** pairs | **171** pairs |

Measurements come from [NHTSA crash-test reports](https://www.nhtsa.gov/research-data/databases-and-software). Development and the locked primary test share no vehicle model families. Raw data and locked test labels stay out of this public repository.

## Where we are now

- [x] Curated the report-labelled pairs and defined the held-out test.
- [x] Completed the preliminary feasibility pilots and project proposal ([pilot notebooks](notebooks/README.md)).
- [x] Explored the development data ([EDA notebook](notebooks/eda_analysis.ipynb)).
- [x] Median baseline: MAE 143.2 mm on the 25 validation pairs; 136.9 ± 28.3 mm over 5 family-grouped folds ([scripts](scripts/)).
- [x] Generation pilot on 2 training vehicles: warp to the barrier, then diffusion repaints the front ([notebook 05](notebooks/05_genai_intermediates_pilot.ipynb)). Earlier methods that failed are listed in the [notebook table](notebooks/README.md).
- [x] Generation on 17 training vehicles with automatic warp settings and a visual check (13 accepted), plus a copying check ([notebook 06](notebooks/06_genai_17_cars_copy_check.ipynb)). The GenAI images are closer to the real after photo than the warp alone for 12 of 13 vehicles. The gap holds in greyscale, so the model is adding damage rather than copying colour. One seed; the generated damage is still milder than the real one.
- [x] Frozen-feature baselines with a ridge head, same splits ([results](results/baselines.md)): DINOv2-small MAE 106.2 mm on validation and 98.2 ± 9.6 mm over 5 folds; ResNet-18 120.4 mm and 103.3 ± 10.6 mm. Both beat the median; the gap between them is within the fold-to-fold spread.
- [ ] Generate intermediate states for all training vehicles, with a larger redraw zone for the hood.
- [ ] Train A, B, C-warp and C-GenAI and compare them on development folds, then once on the locked real test.
