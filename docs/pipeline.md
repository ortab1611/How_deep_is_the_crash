# The pipeline, step by step

Every step says what goes in, what comes out, and which notebook does it. The reasons behind the choices are in the [experiment plan](experiment-plan.md).

```mermaid
flowchart TB
    subgraph data ["1. Training pictures"]
        L["Laboratory photo<br/>+ measured grade"] --> K["Cut-out car<br/><i>YOLO11, SAM</i>"]
        K --> P["Place, size, light and shadow<br/><i>the same for B and C</i>"]
        P --> B["<b>B</b><br/>real road photo"]
        P --> C["<b>C, C3</b><br/>painted scene"]
        C --> F{"Something added<br/>to the car?"}
        F -- "yes, up to 4 tries" --> C
        F -- no --> E["Check by eye"]
        B --> E
    end
    subgraph train ["2. Training"]
        E --> N["DINOv2-small<br/>384 numbers"] --> M["Linear layer<br/>one for every set"]
    end
    subgraph check ["3. Checking"]
        M --> V["Validation<br/>98 real crashes"] --> Q["Lock<br/>31 December 2026"] --> T["Test, once<br/>71 real crashes"]
    end
```

## 1. Cut out the car

| | |
| :-- | :-- |
| In | A photo from a crash test |
| Out | The outline of the car |
| How | YOLO11 finds the car and draws a rough outline. SAM draws the exact one. Where the two disagree, SAM gets up to four clicks, and a click is kept only if the two outlines agree more after it |
| Check | Every outline by eye: the whole crushed front is inside, and nothing of the laboratory is |
| Notebook | [12](../notebooks/12_cut_out_all_cars.ipynb) |

## 2. Put it in a scene

Both versions start from the same empty picture with the car in it. The size, the place, the light and the shadow of the car are the same, so the only difference is where the scene comes from.

| | B: real road | C: generated scene |
| :-- | :-- | :-- |
| Scene | One of 18 free road photos (CC0) | Painted around the car by [a diffusion model made for backgrounds](https://arxiv.org/abs/2404.10157) |
| Horizon | Every road photo is cropped so that the horizon is at 38% of the height | The prompt asks for a horizon at eye level |
| Kind of scene | Day 50%, parking lot 25%, night 25% | The same for every photo |
| Settings | | 30 steps, guidance 7.5, 768 x 576 pixels. All the words are in [`scene_prompts.yaml`](../configs/scene_prompts.yaml) |
| Code | [`scenes.py`](../src/crush/scenes.py) | [`scenes.py`](../src/crush/scenes.py) and notebook 13 |

The car's own pixels go back on top at the end, so the painting model cannot change the damage.

Notebooks: [13](../notebooks/13_make_street_pictures.ipynb), [13b](../notebooks/13b_finish_street_pictures.ipynb), [13c](../notebooks/13c_more_training_sets.ipynb), [18](../notebooks/18_crash_scenes.ipynb).

## 3. Check the painted scenes

A painting model sometimes adds a bumper, a wheel or another car next to the real one. In our task this looks like more damage, and then the picture no longer matches its grade.

![What can go wrong when a model paints the scene](../visuals/generation_problems.jpg)

1. SAM marks the car again in the painted picture. If 0.2% or more of the car's area was added above the wheels, the scene is painted again, up to four times.
2. We looked at every picture. The ones with a problem were painted again or removed.

## 4. Turn every picture into numbers

The longer side of the picture becomes 448 pixels and black is added to make a square, so nothing is cropped. DINOv2-small turns it into 384 numbers. It is used exactly as downloaded.

Code: [`pictures.py`](../src/crush/pictures.py), [`backbone.py`](../src/crush/backbone.py), [`extract_features.py`](../scripts/extract_features.py).

## 5. Train

One linear layer (logistic regression) learns the three grades from the 384 numbers. It is trained separately on every set, with the same settings. There is no randomness, so the same pictures always give the same model.

Code: [`grader.py`](../src/crush/grader.py), [`train.py`](../scripts/train.py), [`train.yaml`](../configs/train.yaml). Notebook: [14d](../notebooks/14d_simple_model.ipynb).

## 6. Compare

The score is macro-F1: the average of the F1 of the three grades, so each grade counts the same. For the interval, the cars are drawn again 10,000 times, and every draw uses the same cars for the two sets. C is better than B only if the whole interval of the difference is above zero.

Code: [`measures.py`](../src/crush/measures.py), [`evaluate.py`](../scripts/evaluate.py). Notebook: [15](../notebooks/15_compare_sets.ipynb).

## 7. Lock, and test once

Before the test we wrote down the model, the settings, the comparisons and a fingerprint of the 36 model files. Notebook [20](../notebooks/20_test.ipynb) checks the fingerprint, gives the same validation answers as before, and only then opens the test photos. It refuses to run a second time.
