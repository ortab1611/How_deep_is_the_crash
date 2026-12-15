# Baselines on the development pairs

Run on 14.12.2026 with:

    python scripts/feature_baseline.py path/to/midterm_data.csv --out path/to/private_outputs

All numbers are in mm, on the 125 development pairs. Holdout = fit on the 100 training pairs, predict the 25 validation pairs. 5 folds = the fixed family-grouped folds in `data/folds_5.csv`, mean ± sample standard deviation over the folds.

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

Per-vehicle predictions and the plot are private and are not in this repository.
