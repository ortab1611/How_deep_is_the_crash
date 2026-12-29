# Experiment plan

Written on 28 December 2026, before any model was trained on these sets. If a rule changes later, we will note the change and the reason here.

This plan covers the stage after the midterm. The earlier plan is in [`midterm/docs/experiment-plan.md`](../midterm/docs/experiment-plan.md).

## 1. The question

We have photos of crashed cars from laboratory tests, but we want a model that works on photos of real crashes. Does placing the laboratory cars in street scenes made with generative AI teach the model better than simply pasting them onto real road photos?

## 2. Input and output

- **Input:** one photo of a car after a frontal crash. The model is not given the car's make, model or length.
- **Output:** one damage grade: `light`, `moderate` or `severe`.

## 3. Damage grades

The grades follow the zones of the Collision Deformation Classification (CDC, SAE J224). The length from the front bumper to the base of the windshield is divided into five equal zones. The grade is the deepest zone the damage reaches.

| Zone reached | Grade |
| :-- | :-- |
| 1 | light |
| 2 | moderate |
| 3 or more | severe |

The zones come from the standard; the three names are ours. For the laboratory cars, the length for each model comes from the Canadian Vehicle Specifications. It is used only to set the correct grade.

## 4. Data

Number of cars:

| Set | Light | Moderate | Severe | Source |
| :-- | --: | --: | --: | :-- |
| Training | 38 + 17 undamaged | 116 | 83 | Laboratory crash tests: NHTSA, and one car from MwRSF |
| Validation | 33 | 33 | 33 | Real crashes (CISS), photographed after towing |
| Test | 30 | 21 | 21 | Real crashes (CISS), photographed at the scene |

The 17 undamaged cars count as light. CISS photos are never used for training.

## 5. Training sets

| Set | Contents |
| :-- | :-- |
| B | Laboratory cars cut out and pasted onto real road photos |
| C | The same cars in street scenes made with generative AI |
| B+C | Both |

We train a separate model on each of the three sets, always from the same starting point. Training on B and C separately lets us measure what the generated scenes add. B+C shows whether using both together helps.

## 6. Model and fairness

- The model is DINOv2-small with one linear layer that predicts the three grades.
- Every set gets the same settings, the same number of training steps and the same 5 random seeds.
- Grades with fewer training photos get a higher weight in the loss.
- Settings are chosen on the validation set only. We pick one configuration, the one with the best average over all the sets, and use it for every set.

## 7. Success rule

The main measure is macro-F1 on the test set: the average of the F1 scores of the three grades, so each grade counts equally.

We will say that C is better than B only if C scores higher and the 95% confidence interval of the difference (C minus B) does not include 0. The interval comes from a bootstrap that resamples cars, using the same cars for both sets. If it includes 0, we will report no clear difference.

We will also report the result for each grade separately.

## 8. Test rule

The test set is opened once, after the model and all settings are locked. Nothing is changed after we see the test results.

## 9. Known limits

- The test set is small (72 cars), so small differences may not be detected.
- Test photos were selected for quality and include no night photos. Results may not hold for poor or dark photos.
- Some training cars are close to the border between two grades, so their grade is less certain.
- We deliberately added light cars to the test set, so it does not show how common each grade is in real crashes. This is another reason to look at each grade separately.
