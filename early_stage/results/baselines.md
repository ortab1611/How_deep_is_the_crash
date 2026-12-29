# Baselines on the development pairs

Run on 14.12.2026 with:

    python early_stage/scripts/feature_baseline.py path/to/midterm_data.csv --out path/to/private_outputs

All numbers are in mm, on the 125 development pairs. Holdout = fit on the 100 training pairs, predict the 25 validation pairs. 5 folds = the fixed family-grouped folds in `early_stage/data/folds_5.csv`, mean ± sample standard deviation over the folds.

| Model | Holdout MAE | Holdout RMSE | 5-fold MAE | 5-fold RMSE |
| :-- | --: | --: | --: | --: |
| Median of the training pairs | 143.2 | 208.1 | 136.9 ± 28.3 | 169.4 ± 32.9 |
| ResNet-18, frozen | 120.4 | 176.4 | 103.3 ± 10.6 | 136.9 ± 22.4 |
| DINOv2-small, frozen | 106.2 | 173.1 | 98.2 ± 9.6 | 127.5 ± 27.1 |

Settings: each photo is resized so its longer side is 448 (DINOv2) or 224 (ResNet-18) and padded to a square with black, with no crop. DINOv2-small is `facebook/dinov2-small` (CLS token); ResNet-18 uses the torchvision ImageNet weights (after pooling). A pair is [before, after, after − before]. The head is StandardScaler + RidgeCV (13 alphas from 0.01 to 10,000), fitted on training pairs only; alpha in the holdout fit was 1000 for both networks. One run, reported as it is.

What the numbers say: both frozen networks beat the median, by about 23 to 37 mm on the holdout and 34 to 39 mm over the folds. The gap between DINOv2-small and ResNet-18 over the folds (5 mm) is smaller than the fold-to-fold spread, so it does not show that one is better. The holdout RMSE stays high for both because of one validation pair with a very large crush that neither network predicts.

## Does the before photo help?

Run on 15.12.2026 with the same command plus `--pair after_only`. The pair is then described by the after photo alone, instead of [before, after, after − before]. Everything else is the same: the same cached features, the same head, the same holdout and folds.

| Model | Pair features | Holdout MAE | Holdout RMSE | 5-fold MAE | 5-fold RMSE |
| :-- | :-- | --: | --: | --: | --: |
| ResNet-18, frozen | before, after, difference | 120.4 | 176.4 | 103.3 ± 10.6 | 136.9 ± 22.4 |
| ResNet-18, frozen | after only | 127.5 | 182.2 | 99.2 ± 13.0 | 136.1 ± 26.6 |
| DINOv2-small, frozen | before, after, difference | 106.2 | 173.1 | 98.2 ± 9.6 | 127.5 ± 27.1 |
| DINOv2-small, frozen | after only | 97.2 | 173.6 | 96.3 ± 13.9 | 125.2 ± 27.8 |

Alpha in the holdout fit with the after photo alone: 1000 for ResNet-18, about 316 for DINOv2-small.

What the numbers say: over the folds the two versions differ by 2 to 4 mm, which is smaller than the fold-to-fold spread. On the holdout the change is +7.1 mm for ResNet-18 and −9.0 mm for DINOv2-small, in opposite directions, on 25 pairs. So adding the before photo gave no measurable gain in this setup. This is one run on 125 pairs with frozen features and a linear head; it does not show that the before photo is useless, only that these baselines gain nothing from it.

## Can the model guess X20 from the before photo alone?

Run on 17.12.2026 with the same command plus `--pair before_only`. The pair is then described by the before photo alone, which shows the car before the test, with no damage. If this comes close to the full pair, the model can reach its accuracy without seeing the crush.

| Model | Pair features | Holdout MAE | Holdout RMSE | 5-fold MAE | 5-fold RMSE |
| :-- | :-- | --: | --: | --: | --: |
| ResNet-18, frozen | before, after, difference | 120.4 | 176.4 | 103.3 ± 10.6 | 136.9 ± 22.4 |
| ResNet-18, frozen | before only | 110.6 | 172.9 | 98.6 ± 13.5 | 131.3 ± 27.5 |
| DINOv2-small, frozen | before, after, difference | 106.2 | 173.1 | 98.2 ± 9.6 | 127.5 ± 27.1 |
| DINOv2-small, frozen | before only | 107.9 | 161.3 | 93.5 ± 12.7 | 120.3 ± 30.0 |

Alpha in the holdout fit with the before photo alone: 1000 for ResNet-18, about 316 for DINOv2-small.

### Paired comparison, vehicle by vehicle

Run with:

    python early_stage/scripts/paired_comparison.py path/to/midterm_data.csv --out path/to/private_outputs

For each of the 125 development pairs it takes the out-of-fold prediction of the 5 fixed folds and compares the absolute error of each version with that of the full pair. The 95% interval of the mean difference resamples the 103 model families, 10,000 times, seed 0.

| Model | Version | MAE (125 pairs) | Minus full, mean | 95% interval | Vehicles worse / better than full |
| :-- | :-- | --: | --: | :-: | :-: |
| ResNet-18 | after only | 99.2 | −4.1 | −9.0 to +1.0 | 55 / 70 |
| ResNet-18 | before only | 98.6 | −4.8 | −10.1 to +0.5 | 58 / 67 |
| DINOv2-small | after only | 96.3 | −1.9 | −7.5 to +3.6 | 61 / 64 |
| DINOv2-small | before only | 93.5 | −4.7 | −9.8 to +0.2 | 54 / 71 |

(Negative = the version has a smaller error than the full pair. Differences are computed from unrounded errors, so they can differ by 0.1 from the rounded MAE values.)

What the numbers say: with both networks, a model that sees only the before photo is not measurably worse than the full pair. Every interval contains zero, so no version is shown to be better or worse than the full pair. The upper ends for before only (+0.5 mm for ResNet-18, +0.2 mm for DINOv2-small) show that the full pair is at most about half a millimetre ahead. So these baselines give no evidence that they use the damage, or they cannot use it with this head: their gain over the median (a point comparison, about 38 to 43 mm over the folds, not tested with an interval) is reached from the before photo alone. We did not test what in the before photo carries it: it could be the car itself, or cues of the photo such as the background, camera, viewpoint or test series. This is one run on 125 pairs with frozen features and a linear head.

Per-vehicle predictions and the plot are private and are not in this repository.
