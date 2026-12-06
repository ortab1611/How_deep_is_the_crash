# How Deep Is the Crush?

**Can synthetic images of intermediate damage improve crush-depth estimates from real crash-test photos?**

**Generative AI course project · HIT · Proposal and feasibility stage**

[Project proposal (PDF)](slides/project-proposal.pdf) · [Experiment plan](docs/experiment-plan.md) · [Data notes](data/README.md)

## What we estimate

The input is a pair of side-view photos of the **same vehicle**, before and after a controlled frontal crash test. The output is an estimate of **X20 in millimetres**: how much the distance from the rear reference point to the left side of the front bumper shortened. X20 is not the maximum crush depth, a damage grade, or a speed estimate.

The central idea is to learn from intermediate crush states created with diffusion. They provide **relative order**, not invented millimetre labels. Real pairs provide the numerical measurements from crash-test reports.

## The experiment

| Variant | Training input | What it learns |
| :-- | :-- | :-- |
| **A · Real only** | Real before/after pairs | Report-based X20 |
| **B · Appearance edits** | Real pairs + background and lighting edits | The original X20, only when the edit preserves the vehicle geometry |
| **C · Intermediate states** | Real pairs + screened intermediate crush images | X20 from real pairs and relative order from generated states |

The planned comparison uses the same DINOv2 backbone and the same held-out real test set. We will compare mean absolute error (**MAE**, in mm) against the training-set median and report how much C changes the error relative to A and B.

## Data at a glance

| Development | Locked primary test | Supplementary evaluation | Total |
| --: | --: | --: | --: |
| 125 pairs | 30 pairs | 16 pairs | **171 pairs** |

The pairs come from [NHTSA Vehicle Crash Test Database reports](https://www.nhtsa.gov/research-data/databases-and-software). Development and the locked test do not share vehicle model families. Raw images and locked test labels are not distributed in this repository.

## Current status

The proposal and preliminary feasibility work are complete. The controlled A/B/C experiment and final results are **not** complete. The current scope is controlled crash tests, not field or forensic deployment.

## Team

**Nathan · Or · Leonid**
