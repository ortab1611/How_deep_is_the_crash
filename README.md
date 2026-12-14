<h1 align="center">How Deep Is the Crush?</h1>

<p align="center">
  <img src="assets/crush-banner.svg" alt="A schematic of a vehicle before and after a crash test, with the front bumper marked" width="960">
</p>

<p align="center">
  <strong>Two photos. One measurement.</strong><br>
  Can AI-generated intermediate damage make that measurement more accurate?
</p>

<p align="center">
  <a href="slides/project-proposal.pdf"><strong>Proposal PDF</strong></a> |
  <a href="docs/experiment-plan.md">Experiment plan</a> |
  <a href="data/README.md">Data notes</a> |
  <a href="notebooks/README.md">Pilot notebooks</a>
</p>

## From a photo pair to millimetres

Put two side-view photos of the **same vehicle** side by side: one before a controlled frontal crash test and one after. We estimate **X20**, the change in distance from a rear reference point to the left side of the front bumper. It's a specific bumper measurement, not the maximum crush depth, a damage grade, or an estimate of speed.

> **A real example:** In NHTSA test **14127**, the distance for a Ford Maverick went from **5,040 mm** to **4,829 mm**. The difference is **211 mm**. That's a measurement from the report, not a prediction. See appendix A2 in the [proposal](slides/project-proposal.pdf).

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

**Scope:** Controlled crash tests. The final experiment has not yet run, and this is not a validated forensic tool.

---

**Nathan, Or & Leonid** | Generative AI course project at HIT
