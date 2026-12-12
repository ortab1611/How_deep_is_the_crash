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
| **C / Change the crush** | Real pairs + screened intermediate crush states | Millimetres from real pairs; **which state is more crushed** from generated images |

A generated state can be more crushed than another without us knowing the difference in millimetres. We use the **order**, not invented measurements. The planned comparison keeps the same DINOv2 backbone across A/B/C and checks mean absolute error on the same real vehicles. A fixed guess based on the training-set median is the sanity check.

## The data

| Development | Locked primary test | Supplementary evaluation | Total |
| :--: | :--: | :--: | :--: |
| **125** pairs | **30** pairs | **16** pairs | **171** pairs |

Measurements come from [NHTSA crash-test reports](https://www.nhtsa.gov/research-data/databases-and-software). Development and the locked primary test share no vehicle model families. Raw data and locked test labels stay out of this public repository.

## Where we are now

- [x] Curated the report-labelled pairs and defined the held-out test.
- [x] Completed the preliminary feasibility pilots and project proposal ([pilot notebooks](notebooks/README.md)).
- [ ] Run a small diffusion pilot and check whether the generated states can be ordered by bumper movement.
- [ ] Train A/B/C and compare them on the locked real test.

**Scope:** Controlled crash tests. The final experiment has not yet run, and this is not a validated forensic tool.

---

**Nathan, Or & Leonid** | Generative AI course project at HIT
