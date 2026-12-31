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

## Validation, three more attempts (30 December 2026)

Same photos. Each attempt changes one thing, and a change is kept only if the average of B, C and B+C rises by at least 0.02. Made with notebooks [14d](../notebooks/14d_simple_model.ipynb) and [14c](../notebooks/14c_more_attempts.ipynb).

| Set | Version before | 1. Simpler model (kept) | 2. Order of the grades | 3. DINOv2-base |
| :-- | --: | --: | --: | --: |
| A | 0.448 | 0.481 | 0.482 | 0.524 |
| B | 0.504 | 0.614 | 0.615 | 0.572 |
| C | 0.515 | 0.542 | 0.551 | 0.544 |
| B+C | 0.530 | 0.550 | 0.550 | 0.533 |
| B+B | 0.526 | 0.560 | 0.561 | 0.584 |
| Average of B, C and B+C | 0.516 | **0.569** | 0.572 | 0.550 |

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

## Test

Not opened yet. Everything is locked in [section 11 of the plan](../docs/experiment-plan.md#11-the-lock), and the test will be opened once.
