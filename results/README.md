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
- B+C has twice as many different pictures as B. The [improvement round](../docs/experiment-plan.md#10-changes) adds a set that checks whether this alone makes a difference.

## Test

Not opened yet. It will be opened once, after all the settings are locked.
