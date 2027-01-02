# Results

The numbers behind every table and chart are in [`tables/`](tables/), and the charts are in [`visuals/`](../visuals/README.md).

## Test (31 December 2026)

71 photos of real crashes, photographed at the scene: 29 light, 21 moderate and 21 severe. The test was opened once, after everything was [locked](../docs/experiment-plan.md#11-the-lock). Made with notebook [20](../notebooks/20_test.ipynb).

**Main result: no clear difference between C and B.** C minus B is +0.042 in macro-F1, with a 95% interval from -0.063 to 0.151. We cannot say that generated scenes teach the model better than real road photos, or worse.

| Set | Macro-F1 | 95% interval | Light found | Moderate found | Severe found |
| :-- | --: | :-- | --: | --: | --: |
| B: pasted on real roads | 0.558 | 0.446 to 0.661 | 18 of 29 | 5 of 21 | 19 of 21 |
| C: generated scenes | 0.600 | 0.488 to 0.703 | 20 of 29 | 7 of 21 | 17 of 21 |
| B+C | 0.556 | 0.444 to 0.658 | 20 of 29 | 5 of 21 | 17 of 21 |
| B+B | 0.556 | 0.450 to 0.658 | 22 of 29 | 4 of 21 | 17 of 21 |
| C3: places where crashes happen | 0.525 | 0.419 to 0.626 | 19 of 29 | 4 of 21 | 17 of 21 |
| A: original laboratory photos | 0.517 | 0.391 to 0.626 | 16 of 29 | 14 of 21 | 7 of 21 |

Guessing gives a macro-F1 of about 0.33.

Secondary comparisons:

| Comparison | Difference in macro-F1 | 95% interval | Result |
| :-- | --: | :-- | :-- |
| B+C minus B | -0.002 | -0.098 to 0.094 | no clear difference |
| B+C minus B+B | 0.000 | -0.075 to 0.079 | no clear difference |
| B minus A | +0.041 | -0.083 to 0.164 | no clear difference |
| C3 minus C | -0.075 | -0.183 to 0.029 | no clear difference |
| C3 minus B | -0.033 | -0.115 to 0.046 | no clear difference |

- **B did not keep its advantage.** B was better than C on validation (0.614 and 0.542), and C is slightly higher on the test. When the training cars are drawn again 400 times, B is higher than C in 45% of them.
- **The models recognise severe damage well.** The AUC for `severe` is 0.87 for B, 0.87 for C and 0.85 for C3. A mix-up of light and severe is rare: 3 of 71 cars for B and 2 for C.
- **Moderate is the weak grade.** The model trained on B calls 11 of the 21 moderate cars severe and 5 light. The model trained on C calls 7 severe and 7 light.
- A is different: it calls 40 of the 71 cars moderate and finds only 7 of the 21 severe ones.

Reference models, macro-F1:

| Model | A | B | C | B+C | B+B |
| :-- | --: | --: | --: | --: | --: |
| Version before, average of 5 seeds | 0.547 | 0.538 | 0.551 | 0.562 | 0.534 |
| DINOv2-base | 0.544 | 0.566 | 0.525 | 0.543 | 0.566 |

CLIP without training reached 0.439. These models also show no clear difference between C and B.

![Confusion tables of the models trained on B and on C](../visuals/test_confusion.png)

### Where the models are wrong

![Three test cars that both models got wrong](../visuals/error_examples.jpg)

We looked at the test photos only after the test, and nothing was changed because of it. The models trained on B and on C are both wrong on 22 of the 71 cars. CISS also recorded how deep every car was crushed, in centimetres, so we can compare.

- **The answers follow the measured depth.** The rank correlation between the predicted grade and the deepest measured crush is 0.69 for B and 0.66 for C.
- **Some cars look worse than they are: 15 of the 22.** Eight light cars got a higher grade, and seven moderate cars were called severe. Most of them have a torn bumper or loose parts. One of the light cars was crushed by only 1 cm, but its bumper hangs off, and both models called it moderate.
- **Some damage is hard to see: 7 of the 22.** Five moderate cars were called light, and two severe cars got a lower grade. In most of them the front is turned away or hidden by another car, or the bumper is still in place. One car was crushed by 100 cm, but it was photographed from behind, and both models called it light.
- **In moderate cars, depth does not explain the errors.** The median crush is 27 cm for those that B called light, 32 cm for those it got right, and 30 cm for those it called severe.

The two groups were sorted by eye, and the answers were known, so the reasons are our reading of the photos and not a measurement.

The first attempt to run the notebook stopped when it connected to Google Drive, before any test photo was read. The same notebook was then run again without changes.

## Validation, first round (29 December 2026)

98 photos of real crashes, 5 seeds. The model is DINOv2-small with a new linear layer, and its last two blocks are trained too. All sets get the same number of training steps. Made with notebooks [14](../notebooks/14_train_damage_grade.ipynb) and [15](../notebooks/15_compare_sets.ipynb).

| Set | Macro-F1 | Light found | Moderate found | Severe found |
| :-- | --: | --: | --: | --: |
| B | 0.504 ± 0.052 | 52% | 38% | 64% |
| C | 0.515 ± 0.023 | 65% | 33% | 59% |
| B+C | 0.530 ± 0.034 | 56% | 41% | 62% |

| Comparison | Difference in macro-F1 | 95% interval | Result |
| :-- | --: | :-- | :-- |
| C minus B | +0.010 | -0.035 to 0.056 | no clear difference |
| B+C minus B | +0.025 | -0.007 to 0.059 | no clear difference |

- Guessing gives a macro-F1 of about 0.33.
- Moderate is the hardest grade. Light and severe are confused with each other in fewer than one photo in ten.
- When only the linear layer was trained, the results were B 0.519, C 0.437 and B+C 0.467. The version above was chosen because its average over the three sets is higher, a rule set before training.
- The same photos were used to choose the settings, so these numbers are a little optimistic.
- B+C has twice as many different pictures as B. The improvement round below checks whether this alone makes a difference.

## Validation, improvement round (30 December 2026)

Same photos, seeds and model. Made with notebooks [14b](../notebooks/14b_improvement_round.ipynb) and [15](../notebooks/15_compare_sets.ipynb).

| Set | Pictures as before | Larger cars |
| :-- | --: | --: |
| A: original laboratory photos | 0.448 ± 0.054 | 0.448 ± 0.038 |
| B | 0.504 ± 0.052 | 0.481 ± 0.036 |
| C | 0.515 ± 0.023 | 0.476 ± 0.031 |
| B+C | 0.530 ± 0.034 | 0.501 ± 0.012 |
| B+B: two real roads for every car | 0.526 ± 0.039 | 0.473 ± 0.041 |
| Average of B, C and B+C | 0.516 | 0.486 |

**The larger cars did not help.** The average went down, so by the rule in the plan we keep the pictures as they were. With larger cars the model found fewer of the severe cars, for example 36% instead of 64% for B.

Comparisons with the pictures as before:

| Comparison | Difference in macro-F1 | 95% interval | Result |
| :-- | --: | :-- | :-- |
| C minus B | +0.010 | -0.035 to 0.056 | no clear difference |
| B+C minus B | +0.025 | -0.007 to 0.059 | no clear difference |
| B+C minus B+B | +0.003 | -0.032 to 0.036 | no clear difference |
| B minus A | +0.057 | -0.017 to 0.127 | no clear difference |

- B+B did about as well as B+C. There is no sign that the generated scenes help more than a second real road.
- The street sets scored higher than A, but the difference is not certain. In A the car is also larger in the picture, so this comparison is not fully fair.
- One training from the first round was repeated as a check. It gave the same answer for 90 of the 98 photos.

## Validation, three more attempts (30 December 2026)

Same photos. Each attempt changes one thing, and a change is kept only if the average of B, C and B+C rises by at least 0.02. Made with notebooks [14d](../notebooks/14d_simple_model.ipynb) and [14c](../notebooks/14c_more_attempts.ipynb).

| Set | Version before | 1. Simpler model (kept) | 2. Order of the grades | 3. DINOv2-base |
| :-- | --: | --: | --: | --: |
| A | 0.448 | 0.481 | 0.482 | 0.524 |
| B | 0.504 | 0.614 | 0.615 | 0.572 |
| C | 0.515 | 0.542 | 0.551 | 0.544 |
| B+C | 0.530 | 0.550 | 0.550 | 0.533 |
| B+B | 0.526 | 0.560 | 0.561 | 0.584 |
| Average of B, C and B+C | 0.516 | **0.569** | 0.572 | 0.549 |

**We keep the simpler model.** DINOv2-small is not trained at all, and one linear layer with strong regularization is added. Attempts 2 and 3 did not add 0.02 to it.

What the kept model finds:

| Set | Light found | Moderate found | Severe found |
| :-- | --: | --: | --: |
| A | 55% | 79% | 19% |
| B | 58% | 58% | 69% |
| C | 61% | 52% | 50% |
| B+C | 61% | 45% | 59% |
| B+B | 64% | 45% | 59% |

| Comparison, kept model | Difference in macro-F1 | 95% interval | Result |
| :-- | --: | :-- | :-- |
| C minus B | -0.072 | -0.146 to -0.003 | B is better |
| B+C minus B | -0.064 | -0.122 to -0.012 | B is better |
| B+C minus B+B | -0.009 | -0.029 to 0.001 | no clear difference |
| B minus A | +0.134 | 0.035 to 0.231 | B is better |

- Moving the cars to a real road helped. The car is larger in the pictures of A, so the comparison with A is not fully fair.
- The intervals cover only luck in the validation photos. When the training cars are also drawn again, the gap between B and C is small and not stable. The details are in the [plan](../docs/experiment-plan.md#10-changes).

## Validation, CLIP without training (30 December 2026)

CLIP compares every photo with written descriptions of the grades. Its macro-F1 is 0.281, below guessing. It called 79 of the 98 cars light. Made with notebook [16](../notebooks/16_zero_shot.ipynb).

## Validation, other generated scenes (30 and 31 December 2026)

- **C2**, painted by the newer FLUX.1 Fill, stopped after a trial. Only 2 of 10 pictures were good, because the model painted extra car parts.
- **C3**, with places where crashes happen, reached 0.537. C3 minus C is -0.005 (-0.079 to 0.073), no clear difference. C3 minus B is -0.077 (-0.140 to -0.021), so B is better. Made with notebooks [18](../notebooks/18_crash_scenes.ipynb) and [19](../notebooks/19_train_on_C3.ipynb).
