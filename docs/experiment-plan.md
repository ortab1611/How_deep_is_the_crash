# Experiment plan

Written on 28 December 2026, before any model was trained on these sets. If a rule changes later, we will note the change and the reason here. Changes so far are in [section 10](#10-changes).

This plan covers the stage after the midterm. The plan for the first question is in [`early_stage/docs/`](../early_stage/docs/experiment-plan.md).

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
| Training | 37 + 17 undamaged | 115 | 83 | Laboratory crash tests: NHTSA, and one car from MwRSF |
| Validation | 33 | 33 | 32 | Real crashes (CISS), photographed after towing |
| Test | 29 | 21 | 21 | Real crashes (CISS), photographed at the scene |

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

- The test set is small (71 cars), so small differences may not be detected.
- Test photos were selected for quality and include no night photos. Results may not hold for poor or dark photos.
- Some training cars are close to the border between two grades, so their grade is less certain.
- We deliberately added light cars to the test set, so it does not show how common each grade is in real crashes. This is another reason to look at each grade separately.

## 10. Changes

### 29 December 2026: one improvement round, before opening the test

We trained the models on B, C and B+C and measured them on the validation photos. The test set has not been opened.

**First validation results.** Macro-F1, average of 5 seeds. Guessing gives about 0.33.

| Trained part | B | C | B+C |
| :-- | --: | --: | --: |
| Linear layer only | 0.519 | 0.437 | 0.467 |
| Linear layer and the last two DINOv2 blocks | 0.504 | 0.515 | 0.530 |

By the rule in section 6, we use the second option for every set. The difference C minus B is 0.010, with a 95% interval from -0.035 to 0.056, so there is no clear difference on validation.

**What we change, and why**

1. **Larger cars in the training pictures.** In our training pictures the car takes up about 60% to 70% of the width. In photos of real crashes it usually fills the frame. During training we will crop each picture at random around the car, so that the car takes up between 75% and 100% of the width. The whole car stays in the picture, and on average about half of the picture is still background. Every set gets the same treatment.
2. **A new set, B+B.** B+C has twice as many different pictures as B, and that alone could help. B+B has the same number of pictures as B+C: every car is pasted onto two different roads. If B+C is not better than B+B, we cannot say that the generated scenes are the reason for an improvement.
3. **A new set, A.** The original laboratory photos, with no new scene. It is a reference point that shows whether moving the cars to a street helps at all. In these photos the car already takes up about 85% of the width, so A and B can be compared fairly only with the larger cars.

**Rules, set before training**

- We keep the larger cars only if the average validation macro-F1 of B, C and B+C rises by at least 0.02. If not, we use the pictures as they were. The choice is the same for every set.
- A and B+B do not affect this choice.
- C against B is still the main comparison, with the success rule in section 7. B+C against B+B, and A against B, are secondary comparisons.
- This is the only improvement round. After it we lock everything and open the test once.

**Photos that were left out.** We removed four training photos after looking at every picture: in one a wheel was missing from the cut-out, in one laboratory equipment stood in front of the car, and in two the front was too dark to see the damage. We removed one validation photo because the front of the car was hidden. The table in section 4 has the updated numbers.

### 30 December 2026: up to three more attempts, before opening the test

**What the first round showed.** The larger cars did not help. The average validation macro-F1 of B, C and B+C went down from 0.516 to 0.486, so by the rule we keep the pictures as they were. B+B reached almost the same score as B+C (0.526 and 0.530), so there is no sign that the generated scenes help more than a second real road. All the numbers are in the [results](../results/README.md).

**What we change, and why.** We wrote that there would be only one round. There is still time before the deadline and the test set is still closed, so we allow up to three more attempts:

1. **A simpler model.** Only the linear layer is trained, with stronger regularization. The training set is small, and a simpler model can memorise less of it. A first trial on the validation photos gave an average of about 0.57, but this version was found by trying things on the same photos, so the number may be too high. We will add the exact settings and the number of versions that were tried here before the full run.
2. **Teaching the order of the grades.** In the loss so far, calling a light car severe costs the same as calling it moderate. We add the expected distance between the predicted and the true grade to the loss, with a weight of 1.
3. **A larger model.** DINOv2-base instead of DINOv2-small, with everything else the same.

**Rules for the attempts**

- They run in this order. Each attempt starts from the best version that was kept so far and changes only one thing.
- A change is kept only if the average validation macro-F1 of B, C and B+C rises by at least 0.02, compared with the version kept so far. The settings are the same for every set.
- We report every attempt, also the ones that did not help.
- With every attempt it is more likely that a gain on these 98 photos is luck. This is why there are at most three, and why only the test result counts for our conclusion.
- We lock everything by the evening of 2 January 2027, and then open the test once. C against B is still the main comparison.

**A model without training.** We also add a reference point: CLIP (`clip-vit-large-patch14-336`), a ready-made model that we do not train. It compares each photo with a few written descriptions of every grade. The descriptions are in notebook 16. They were written before CLIP saw any photo, and we do not change them after the result. This is not one of the three attempts and does not affect any choice. It runs once on the validation photos, and once on the test photos when the test set is opened.

#### Settings of attempt 1 (added on 30 December, before its full run)

- DINOv2-small stays exactly as downloaded. The two blocks are not trained.
- Its 384 numbers for every picture are scaled to mean 0 and standard deviation 1 on the training pictures.
- On top of them: logistic regression with an L2 penalty, `C = 0.003`, where a smaller `C` means stronger regularization. Every grade counts the same.
- No random changes to the pictures. There are no training steps, and every seed gives the same answers.

**What was tried first.** Eight strengths were scored on the validation photos. The average of B, C and B+C went from 0.375 for the weakest to 0.610 for the strongest. We do not use the strongest. The strength was chosen again on laboratory cars that the model did not see, without the validation photos, and that gave 0.003, with an average of 0.569 on validation. The idea to use a simpler model did come after we saw validation results. The same kind of model was also used in a side experiment with new camera angles, scored on the same validation photos. It did not change these settings.

**What we already know.** The average is above the needed 0.536, so this attempt will be kept. The gain is 0.053, with a 95% interval from -0.004 to 0.108. With this model B scores higher than C on validation: C minus B is -0.072, with an interval from -0.145 to -0.003. The rule looks at the average of the three sets and not at which set wins, so this does not affect the choice. The full run adds the sets A and B+B.

**What this means for attempts 2 and 3.** Both start from this model, so they also have no training steps.

- Attempt 2 adds the order of the grades to the loss and keeps `C = 0.003`.
- Attempt 3 uses DINOv2-base, which gives 768 numbers for every picture. The strength is chosen again in the same way, on laboratory cars only.

#### A second generated set, C2 (added on 30 December, before we saw any picture of it)

**Why.** After the three attempts, B still scores higher than C on the validation photos with the model we keep. In C the street is painted by a model from 2024. We want to know if a newer and larger model, FLUX.1 Fill, gives better training pictures. The idea came after we saw the validation results, so C2 is an extra set and does not replace C.

**What stays the same as in C.** The 307 photos, the car, its size and place, the shadow, the light, the kind of scene for every photo, the prompts, and the automatic filter with up to four tries. Two things come with the new model: it paints at 1024 x 768 instead of 768 x 576, and it has no list of things to avoid.

**Rules, set before we saw any picture**

1. A trial on 10 cars drawn at random (notebook 17). We go on to all the photos only if at least 8 of the 10 pictures are good, and only if all of them can be ready by the evening of 1 January 2027.
2. All 307 pictures are made with the settings of the trial, and every picture is checked by eye.
3. The model we keep is trained once on C2, with the same settings as for the other sets.
4. C against B is still the main comparison. C2 against B and C2 against C are secondary comparisons. We report C2 also if it does not help, and also if it stops after the trial.
5. The date of the lock does not move: the evening of 2 January 2027. If C2 is not ready by then, it is not part of the test.

**Result of the trial (30 December, evening): we stop here, and C2 is not made.** Only 2 of the 10 pictures were good, and both were borderline. The rule needed 8. The pixels of the car itself did not change, but FLUX.1 Fill painted more car around it: longer bumpers, loose parts next to the crushed front, a roof rack, and once two motorcycle wheels under the front. In our task this looks like more damage, so the picture would no longer match its grade. The automatic filter also found added parts in 9 of the 10 pictures.

One picture took 1.4 minutes on a Mac with 128 GB of memory, so time was not the problem. We did not change the prompts or the settings and try again. C keeps its older model, which was [made to avoid this problem](https://arxiv.org/abs/2404.10157).

#### A set with crash-like scenes, C3 (added on 30 December, before we saw any picture of it)

**Why.** In C every car stands on a city street or in a parking lot. Real crashes also happen in other places. On laboratory cars that the model did not see, C reaches 0.633, and on the validation photos only 0.542. B stays about the same, 0.615 and 0.614. One possible reason is that the scenes in C do not look like the places of real crashes. This is only a guess, and it came after we saw the validation results. A generative model can paint any place we ask for, so we can check it.

**What changes.** Only the description of the place. There are six: a country road, an intersection, a highway, a street with houses, a gravel roadside and a suburban road. The exact words are in notebook 18. They come from general knowledge. No test photo was opened for this, and the words do not change after we see results. We do not ask for broken parts on the road, because they would look like damage.

**What stays the same as in C.** The model that paints and its settings, the list of things to avoid, the filter with up to four tries, the 307 photos, the car, its size and place, the shadow, and the kind of light. The places are shared out evenly inside every grade and kind of light.

**Rules, set before we saw any picture**

1. A trial on the same 10 cars as for C2. The filter is part of the method here, as in C, so the pictures are judged after it. We go on only if at least 8 of the 10 pictures are good, and only if everything can be ready by the evening of 1 January 2027.
2. Every one of the 307 pictures is checked by eye.
3. The model we keep is trained once on C3, with the same settings as for the other sets.
4. C against B is still the main comparison. C3 against C and C3 against B are secondary, and we report them also if C3 does not help.
5. If C3 is better than B, it does not show that generated scenes are better than real roads in general, because the kind of place changed too and B did not get the same change.
6. This is the last set we add. We lock by the evening of 2 January 2027, with or without C3.

**Result of the trial (30 December, evening): we go on.** 9 of the 10 pictures were good. In the tenth, the model painted a long antenna on the roof, so that picture is painted again. No parts were added next to the crushed front in any of them. Two of the ten needed a second try because of the filter. One painting took about 16 seconds on a T4 GPU.

**All the pictures (31 December).** The 307 pictures were painted and every one was checked by eye. 13 were painted again, the one from the trial and 12 more: in two of them the car seemed to float above the road, and in the others something outside the car looked like a part of it or like more damage. The new pictures of these 13 were good. The model was not trained on C3 before this check.

**Result on validation (31 December): C3 does not help.** Macro-F1 of the kept model, trained once on each set:

| Set | macro-F1 | light found | moderate found | severe found |
|---|---|---|---|---|
| B | 0.614 | 0.58 | 0.58 | 0.69 |
| C | 0.542 | 0.61 | 0.52 | 0.50 |
| C3 | 0.537 | 0.61 | 0.39 | 0.62 |

C3 minus C is -0.005 (95% interval -0.079 to 0.073), no clear difference. C3 minus B is -0.077 (-0.140 to -0.021), so B is better. B and C gave the same scores as in attempt 1.

So the reason we guessed, that the scenes in C do not look like the places of real crashes, is not supported. A look at the results afterwards, not planned before: on laboratory cars that the model did not see, B, C and C3 are about the same (0.627, 0.637 and 0.657), also when the model is trained on one set and tested on another (0.615 to 0.653). The gap to B appears only on real photos, and we do not know why.

This was the last set. The next step is the lock.

#### Why C scores lower than B: a look at the validation results (31 December, not planned before)

No model was changed and no setting was chosen here.

- **The kind of scene is not linked to the grade.** Day, night and parking lot are shared out equally between the grades in B and in C, and so are the 18 roads of B.
- **Both models react to the background about equally.** When only the background of a laboratory car changes, each model changes its answer for about 15% to 20% of the pictures.
- **B, C and C3 separate the severe cars from the others equally well.** The AUC is 0.80 for all three. The model trained on C says `severe` less often, 26 times against 38 for B, so it misses more severe cars.
- **The gap depends on which cars were in the training set.** We drew the training cars again 400 times. B scored higher than C in 67% of them, and the average difference was 0.02.

So the gap on validation may be partly luck. We do not move the border between the grades for C, because that would fit the model to these 98 photos.

## 11. The lock

Written on 31 December 2026, before the test set was opened. Nothing below changes after we see the test results.

**The model.** DINOv2-small exactly as downloaded, and one linear layer on top of it (logistic regression, `C = 0.003`), with the settings of attempt 1. There is one trained model for each set: A, B, C, B+C, B+B and C3.

**The test set.** 71 photos of 71 cars: 29 light, 21 moderate and 21 severe.

- The list had 72 photos. One light car is missing (`2406149_v1`), because we have no file for it. It was removed before any model saw the test photos.
- The photos were chosen by eye for quality before any model was trained. The models have not seen them.
- Two photos are small, 180 x 240 and 320 x 240 pixels. They stay in the test.
- The photos are resized in the same way as the validation photos.
- Fingerprint (SHA-256) of the table and the photos: `a047c0cc9c1befac8529f0aa99afcf03993fde385e66be43c94994475ad7cbbc`.

**The main result.** Macro-F1 of C minus B, with a 95% interval from drawing the test cars again 10,000 times. The rule in section 7 decides.

**Secondary results.** They do not change the main result.

- B+C minus B, B+C minus B+B, B minus A, C3 minus C, and C3 minus B.
- How many cars of each grade every model finds.
- The AUC for `severe` of B, C and C3.
- The difference between the sets when the training cars are drawn again 400 times. We added this check and the AUC after the look at the validation results above.

**Reference models, for comparison only.** The version before the simple model, where the last two blocks of DINOv2 are trained, DINOv2-base, and CLIP without training.

**How the test is opened.** Notebook 20 first runs without the test photos and checks that every saved model gives the same answers on validation as before. It then writes a fingerprint of every model file. The test runs once, and it stops before opening the photos if any file has changed.

**The rehearsal (31 December).** It passed. All 36 model files, and CLIP, gave exactly the same answers on the 98 validation photos as before. Fingerprint (SHA-256) of the 36 model files together: `10d7d3b0a19732c5df51db6167897fd5724a01a077daa5ebe9ede1beca878b3b`. The test photos were not opened.
