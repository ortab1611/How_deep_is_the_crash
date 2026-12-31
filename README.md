<h1 align="center">How Deep Is the Crush?</h1>

<p align="center">
  One photo of a car after a frontal crash. How deep is the damage: <strong>light</strong>, <strong>moderate</strong> or <strong>severe</strong>?
</p>

<p align="center">
  <a href="docs/experiment-plan.md">Experiment plan</a> |
  <a href="notebooks/README.md">Notebooks</a> |
  <a href="results/README.md">Results</a> |
  <a href="data/README.md">Data</a> |
  <a href="docs/previous-work.md">Previous work</a> |
  <a href="early_stage/README.md">Early stage</a>
</p>

## The question

Crash-test laboratories measure exactly how deep every car was crushed, but their photos look nothing like a photo from a real accident. We want a model that learns from the laboratory cars and works on real ones, so we cut the cars out and put them in street scenes.

**Do scenes painted by a generative model teach the damage model better than simply pasting the cars onto real road photos?**

```mermaid
flowchart LR
    A["Crash-test photo<br/>with a measured crush depth"] --> B["Cut out the car"]
    B --> C["<b>B</b>: paste it on a<br/>real road photo"]
    B --> D["<b>C</b>: a generative model<br/>paints a street around it"]
    C --> E["Train the same model<br/>on B, on C and on B+C"]
    D --> E
    E --> F["Measure on photos<br/>of real crashes"]
```

The pixels of the car always come from the original photo, so the damage stays as it was measured. Only the light on the car changes, by the same amount in B and in C.

## Where we are

*31 December 2026.* The test set of real crashes was opened once, after everything was [locked](docs/experiment-plan.md#11-the-lock).

**There is no clear difference between generated scenes and real road photos.** C minus B is +0.042 in macro-F1, with a 95% interval from -0.063 to 0.151.

| Trained on | Pictures | Validation, 98 photos | Test, 71 photos |
| :-- | --: | --: | --: |
| **B**: pasted on real roads | 307 | 0.614 | 0.558 |
| **C**: generated scenes | 307 | 0.542 | 0.600 |
| **B+C**: both | 614 | 0.550 | 0.556 |
| **B+B**: two real roads for every car | 614 | 0.560 | 0.556 |
| **C3**: generated places where crashes happen | 307 | 0.537 | 0.525 |
| **A**: the original laboratory photos | 307 | 0.481 | 0.517 |
| CLIP, without training | | 0.281 | 0.439 |
| Guessing | | about 0.33 | about 0.33 |

*Macro-F1. The settings were chosen on the validation photos.*

The model never saw a real crash in training, and it does better than guessing on real crashes. It finds most of the severe cars, 19 of 21 with B and 17 of 21 with C. Moderate damage is hard: only 5 and 7 of 21 are found. More numbers are in the [results](results/README.md).

## What the grades mean

The grade is how deep the front was pushed in, not how bad the car looks. A car with its bumper torn off can still be light, if the structure behind it did not move. The grades follow the zones of the SAE J224 standard: the length from the front bumper to the base of the windshield is divided into five equal zones, and the grade is the deepest zone the damage reaches.

| Zone reached | Grade |
| :-- | :-- |
| 1 | light |
| 2 | moderate |
| 3 or more | severe |

## Repository map

| Path | Contents |
| :-- | :-- |
| [`docs/`](docs/experiment-plan.md) | The experiment plan, with every change and its reason, and previous work |
| [`notebooks/`](notebooks/README.md) | The work in order: cut out the cars, make the pictures, train, compare |
| [`results/`](results/README.md) | Results so far |
| [`data/`](data/README.md) | Where the photos come from, and why they are not here |
| [`early_stage/`](early_stage/README.md) | The work from before the topic changed, including the proposal and the midterm presentation |

## Running the code

```bash
git clone https://github.com/ortab1611/How_deep_is_the_crash.git
cd How_deep_is_the_crash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The photos are private, but six notebooks run without them on made-up pictures or answers: [14](notebooks/14_train_damage_grade.ipynb), [14b](notebooks/14b_improvement_round.ipynb), [14d](notebooks/14d_simple_model.ipynb), [14c](notebooks/14c_more_attempts.ipynb), [15](notebooks/15_compare_sets.ipynb) and [16](notebooks/16_zero_shot.ipynb). This shows that the code works; the numbers mean nothing.

**Limits.** This is a course project. It is not a validated tool for insurance or accident investigation. The sets of real crashes are small, so small differences may not be detected.

---

**Nathan, Or & Leonid** | Generative AI course project at HIT
