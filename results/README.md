# Results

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

## Test

Not opened yet. It will be opened once, after all the settings are locked.
