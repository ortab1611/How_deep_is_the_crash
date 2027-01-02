<h1 align="center">How Deep Is the Crush?</h1>

<p align="center">
  One photo of a car after a frontal crash. How deep is the damage: <strong>light</strong>, <strong>moderate</strong> or <strong>severe</strong>?
</p>

<p align="center">
  <a href="https://github.com/ortab1611/How_deep_is_the_crash/actions/workflows/tests.yml"><img src="https://github.com/ortab1611/How_deep_is_the_crash/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://colab.research.google.com/github/ortab1611/How_deep_is_the_crash/blob/main/notebooks/21_try_it.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
</p>

<p align="center">
  <a href="docs/pipeline.md">Pipeline</a> |
  <a href="docs/experiment-plan.md">Experiment plan</a> |
  <a href="results/README.md">Results</a> |
  <a href="models/README.md">Models</a> |
  <a href="data/README.md">Data</a> |
  <a href="notebooks/README.md">Notebooks</a> |
  <a href="slides/README.md">Slides</a> |
  <a href="docs/previous-work.md">Previous work</a>
</p>

![The project in one picture: a laboratory car is cut out, put on a real road or in a generated scene, and a model trained on these pictures grades real crashes](visuals/visual_abstract.jpg)

## Contents

[Motivation](#motivation) | [The task](#the-task) | [Data](#data) | [Training pictures](#training-pictures) | [Model](#model) | [Results](#results) | [Where it fails](#where-it-fails) | [Run it](#run-it) | [Repository map](#repository-map) | [Limits](#limits) | [Team](#team)

## Motivation

Someone photographs a damaged car with a phone and reports it to an insurer. Knowing how deep the damage goes, and not only how bad it looks, could help decide what to do next.

Crash-test laboratories measure exactly how deep every car was crushed, but their photos look nothing like a photo from a real accident. We want a model that learns from the laboratory cars and works on real ones. So we cut the cars out and put them in street scenes, in two ways, and ask:

**Do scenes painted by a generative model teach the damage model better than simply pasting the cars onto real road photos?**

**The answer: we found no clear difference.** On 71 real crashes the generated scenes scored 0.600 and the real roads 0.558, and the 95% interval of the difference, -0.063 to 0.151, includes zero.

## The task

| | |
| :-- | :-- |
| **Input** | One photo of a car after a frontal crash. The model is not told the make or the length of the car |
| **Output** | One grade: `light`, `moderate` or `severe` |
| **Score** | Macro-F1, the average F1 of the three grades. Guessing gives about 0.33 |

The grade is how deep the front was pushed in, not how bad the car looks. A car with its bumper torn off can still be light, if the structure behind it did not move.

![A light, a moderate and a severe car from the test, with the zones of each grade](visuals/grades.jpg)

*The grades follow the zones of the SAE J224 standard. The names light, moderate and severe are ours.*

## Data

| Set | Cars | Light | Moderate | Severe | Source |
| :-- | --: | --: | --: | --: | :-- |
| Training | 252, in 307 photos | 54 | 115 | 83 | Laboratory crash tests (NHTSA, and one car from MwRSF) |
| Validation | 98 | 33 | 33 | 32 | Real crashes (CISS), after towing |
| Test | 71 | 29 | 21 | 21 | Real crashes (CISS), at the scene |

- Real crashes are never used for training, and no crash is in both validation and test.
- The settings were chosen on validation. The test was opened once, after everything was [locked](docs/experiment-plan.md#11-the-lock).
- The full photo sets are private. Six [sample photos](data/samples/README.md) are here, so the model can be tried. Sources, rules and licenses are in the [data page](data/README.md).

## Training pictures

![Four cars in the sets A, B, C and C3](visuals/training_sets.jpg)

| Set | What the model learns from | Pictures | Why we need it |
| :-- | :-- | --: | :-- |
| **B** | Cars pasted on real road photos | 307 | The main comparison |
| **C** | The same cars in generated scenes | 307 | The main comparison |
| B+C | Both | 614 | Does using both help? |
| B+B | Every car on two different roads | 614 | Is it only the number of pictures? |
| A | The original laboratory photos | 307 | Does moving to the street help at all? |
| C3 | Generated places where crashes happen | 307 | Does the kind of place matter? |

```mermaid
flowchart LR
    A["Laboratory photo<br/>with a measured grade"] --> B["Cut out the car<br/>YOLO11, SAM"]
    B --> C["<b>B</b>: paste it on a<br/>real road photo"]
    B --> D["<b>C</b>: a diffusion model<br/>paints a scene around it"]
    D --> F{"Added parts?"}
    F -- "yes: paint again" --> D
    F -- no --> G["Check by eye"]
    C --> G
    G --> H["Train one linear layer<br/>on DINOv2 features"]
    H --> I["Grade photos<br/>of real crashes"]
```

The car is the same in B and in C: the same pixels, size, place, shadow and light. The kind of scene (day, parking lot or night) is also the same, and it is shared out evenly between the grades.

**The scenes** come from [photo-background-generation](https://huggingface.co/yahoo-inc/photo-background-generation), a diffusion model made to paint a background without extending the object. The [prompts and settings](configs/scene_prompts.yaml) are in one file. For example, a day scene:

> a car standing on a city street, asphalt road, ordinary buildings in the background, horizon, daylight, eye-level phone photo, realistic

**Quality.** The painting model can add a wheel or a bumper that looks like more damage. A filter with SAM asks for a new painting up to four times, and after that we checked every picture by eye. A newer model, FLUX.1 Fill, gave only 2 good pictures out of 10, so we did not use it.

![Mistakes of the painting models, and a good picture](visuals/generation_problems.jpg)

Every step is explained in [the pipeline](docs/pipeline.md).

## Model

DINOv2-small turns a photo into 384 numbers, and one linear layer turns the numbers into a grade. DINOv2 is used as downloaded, and only the linear layer is trained.

| Setting | Value |
| :-- | :-- |
| Picture | Longer side 448 pixels, black added to make a square |
| Backbone | `facebook/dinov2-small`, CLS token, not trained |
| Trained part | Logistic regression, L2 penalty, `C = 0.003`, every grade counts the same |
| Randomness | None. The same pictures always give the same model |
| Hardware | A few seconds on a CPU, after the features are ready |

We started with a model that also trained the last two blocks of DINOv2. With only 307 photos, training less worked better. A change was kept only if it added at least 0.02, a rule we set in advance.

![Validation score of every version of the model](visuals/model_attempts.png)

## Results

![Test score of every training set with its 95% interval](visuals/test_scores.png)

| Trained on | Validation, 98 photos | Test, 71 photos | 95% interval, test |
| :-- | --: | --: | :-- |
| **B**: real roads | 0.614 | 0.558 | 0.446 to 0.661 |
| **C**: generated scenes | 0.542 | 0.600 | 0.488 to 0.703 |
| B+C | 0.550 | 0.556 | 0.444 to 0.658 |
| B+B | 0.560 | 0.556 | 0.450 to 0.658 |
| C3 | 0.537 | 0.525 | 0.419 to 0.626 |
| A: laboratory photos | 0.481 | 0.517 | 0.391 to 0.626 |
| CLIP, not trained | 0.281 | 0.439 | 0.318 to 0.556 |

*Macro-F1. Numbers as tables: [validation](results/tables/validation_results.csv), [test](results/tables/test_results.csv).*

- **The model learned something real.** It never saw a real crash in training, and every training set beats guessing on real crashes.
- **Generated or real scenes: no clear difference.** B was ahead on validation and C is slightly ahead on the test. The two sets are too small to separate them.
- **More pictures did not help.** B+C and B+B have twice as many pictures and score about the same as B.
- **Severe damage is found well.** 19 of 21 severe cars with B, and 17 of 21 with C. Moderate is hard: 5 and 7 of 21.

<details>
<summary><strong>More charts: the differences, the confused grades, and validation against test</strong></summary>

![Differences between the sets, all with intervals that include zero](visuals/test_differences.png)

![Confusion tables for B and C](visuals/test_confusion.png)

![Scores on validation and on the test](visuals/validation_and_test.png)

</details>

All the numbers, also of the versions that did not help, are in the [results page](results/README.md).

## Where it fails

Both models were wrong on 22 of the 71 cars. We looked at these photos after the test, and nothing was changed because of it.

![Three test cars that both models got wrong](visuals/error_examples.jpg)

- **The car looks worse than it is (15 of 22).** Torn bumpers and loose parts look like depth.
- **The damage is hard to see (7 of 22).** The front is turned away or hidden, or the bumper is still in place.

## Run it

**In the browser.** [Open the demo in Colab](https://colab.research.google.com/github/ortab1611/How_deep_is_the_crash/blob/main/notebooks/21_try_it.ipynb). It grades six real crashes, or your own photo.

**On your computer.** Python 3.10 or newer.

```bash
git clone https://github.com/ortab1611/How_deep_is_the_crash.git
cd How_deep_is_the_crash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps -e .

python scripts/predict.py data/samples/*.jpg
```

With conda: `conda env create -f environment.yml`.

**Train and compare, from pictures to results.** This needs your own pictures with a small table, in the [format of the data page](data/README.md#format).

```bash
# 1. Every picture becomes 384 numbers
python scripts/extract_features.py data/train/train.csv --out outputs/train.npz
python scripts/extract_features.py data/validation/validation.csv --out outputs/validation.npz

# 2. Train one model for every set
python scripts/train.py outputs/train.npz --out outputs/models

# 3. Score the models, with 95% intervals
python scripts/evaluate.py outputs/validation.npz --models outputs/models --out outputs/validation
```

### What can be reproduced

| | Without our photos | With our photos |
| :-- | :--: | :--: |
| The answers of all six models on the sample photos | yes | yes |
| The test score of B and C from the counted answers | yes | yes |
| All the charts, with `python scripts/make_figures.py` | yes | yes |
| The training pictures, the trained models and the full results | no | yes |

The [tests](tests/) check the first two and run on GitHub after every change. We also ran `train.py` and `evaluate.py` on our own features: B, C, B+C and C3 came out the same as the saved models (weights equal to five digits), and the test table came out identical.

## Repository map

```text
How_deep_is_the_crash/
├── src/crush/        the method as a small Python package
├── scripts/          extract features, train, evaluate, predict, draw the charts
├── configs/          all the settings, and the prompts of the generated scenes
├── models/           the six locked models, 16 KB each
├── notebooks/        the work in order, 12 to 21
├── results/          what we found, and the numbers as tables
├── visuals/          every figure on this page
├── data/             where the photos come from, and six samples
├── docs/             the pipeline, the experiment plan, previous work
├── slides/           proposal, midterm and final presentation
├── tests/            automatic checks
└── early_stage/      the first question of the project, until the midterm
```

**The topic changed after the midterm.** We first estimated the crush in millimetres from a pair of photos, before and after. That work is kept in [`early_stage/`](early_stage/README.md).

## Limits

- This is a course project. It is not a validated tool for insurance or accident investigation.
- The sets of real crashes are small, so a small difference between B and C may exist and not show.
- The validation photos were used to choose the settings, so the validation scores are a little optimistic.
- The real photos were chosen for quality, without night photos. Only frontal crashes were tested.

## Team

| | Main work |
| :-- | :-- |
| **Or Tabachnik** | Choosing and testing the ways to generate scenes, set C3, collecting the real crashes, coordination |
| **Leonid Molchanovsky** | Cutting out the cars, painting the street pictures, checking all the picture pairs, running the C3 training and the test |
| **Nathan Hai Vishnevski** | Training the models, the improvement round and the three attempts, the trial of FLUX.1 Fill |

Generative AI course, HIT, 2026-2027. Lecturer: Dr. Alexander Apartsin. We used Claude (Anthropic) to help write code, notebooks and documentation.

**Main tools:** [DINOv2](https://arxiv.org/abs/2304.07193), [photo-background-generation](https://arxiv.org/abs/2404.10157), [Segment Anything](https://arxiv.org/abs/2304.02643), [YOLO11](https://docs.ultralytics.com/models/yolo11/). **Photos:** NHTSA and CISS. **License:** the code is under [MIT](LICENSE). The photos are not part of this license. To cite the project, use [CITATION.cff](CITATION.cff).
