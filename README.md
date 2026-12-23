<h1 align="center">How Deep Is the Crush?</h1>

<p align="center">
  <img src="assets/crush-banner.svg" alt="A schematic of a vehicle before and after a crash test, with the front bumper marked" width="960">
</p>

<p align="center">
  Estimating frontal crash damage from photos, and testing whether generated images help.
</p>

<p align="center">
  <a href="midterm/README.md"><strong>Midterm stage</strong></a> |
  <a href="slides/README.md">Slides</a> |
  <a href="data/README.md">Data</a> |
  <a href="docs/previous-work.md">Previous work</a>
</p>

> **Status, December 2026.** The first stage is complete and documented in [`midterm/`](midterm/README.md). After the midterm feedback we are redefining the research question around photos taken outside the laboratory. The new question and plan will be added here once they are settled.

## What we have so far

The first stage estimated **X20**, how far the left side of the front bumper moved back in a crash test, from one photo before the test and one after it.

| Model, 125 development pairs, 5 folds | Mean absolute error |
| :-- | --: |
| Always guess the training median | 136.9 ± 28.3 mm |
| ResNet-18, pretrained, no training on our images | 103.3 ± 10.6 mm |
| DINOv2-small, pretrained, no training on our images | 98.2 ± 9.6 mm |
| DINOv2-small, **before photo only** | 93.5 ± 12.7 mm |

The last row matters most. A model that never saw the damage did about as well as one that did, so these numbers give no evidence that the models read the damage. The [midterm summary](midterm/README.md) covers this, the image generation pilots, and what failed.

## Repository map

| Path | Contents |
| :-- | :-- |
| [`midterm/`](midterm/README.md) | The first stage: plan, notebooks, scripts and results |
| [`data/`](data/README.md) | Where the data comes from, how to rebuild it, and the fixed folds |
| [`docs/`](docs/previous-work.md) | Previous work |
| [`slides/`](slides/README.md) | Proposal and midterm decks |
| [`notebooks/`](notebooks/README.md) | Pilots after the midterm |

Code and results of the next stage will go in `scripts/` and `results/` at the top level.

## Setup

```bash
git clone https://github.com/ortab1611/How_deep_is_the_crash.git
cd How_deep_is_the_crash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The [midterm README](midterm/README.md#running-the-baselines) lists the commands and the numbers they should give. The photos and measurements are not in this repository; the [data notes](data/README.md) explain how to rebuild them.

**Scope:** controlled crash tests only, so far. This is not a validated forensic or insurance tool.

---

**Nathan, Or & Leonid** | Generative AI course project at HIT
