# Sanity check of the synthetic intermediates

Run on 15.12.2026 with:

    python early_stage/scripts/synthetic_sanity_check.py path/to/midterm_data.csv --images path/to/g07_images --out path/to/private_outputs

Question: does the existing frozen DINOv2-small + ridge baseline (`early_stage/scripts/feature_baseline.py`) react to the synthetic intermediates the way a crush should? Its X20 prediction should rise with the crush level t, and we ask whether it rises more for the GenAI images than for the warp-only images.

Settings: 17 training vehicles, each with warp-only and warp + GenAI images at t = 0.25, 0.5, 0.75 and 1 (the synthetic intermediates described in the README). For each vehicle the head is fitted on the real pairs of the folds that exclude it (`early_stage/data/folds_5.csv`), so the model never saw the vehicle and nothing synthetic is trained on. A synthetic image S is scored as the pair [before, S, S − before]; t = 0 is the real before photo in the place of S.

Mean prediction in mm per crush level:

| Kind | t = 0 | t = 0.25 | t = 0.5 | t = 0.75 | t = 1 | Mean rho | Vehicles with rho > 0 | Slope | MAE at t = 1 |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Warp only | 335.6 | 340.9 | 345.5 | 343.9 | 350.9 | 0.50 | 16 / 17 | 0.25 | 111.9 |
| Warp + GenAI | 335.6 | 342.7 | 344.3 | 342.7 | 345.1 | 0.27 | 12 / 17 | 0.24 | 110.9 |

Rho is the Spearman correlation between t and the prediction, per vehicle, over the five levels. Slope is the least-squares slope of the prediction against t × X20 over all vehicles and levels. A model that tracked the crush exactly would give a slope of 1; the slope is pooled over vehicles, so the per-vehicle rho is the cleaner measure. MAE at t = 1 is against the real X20.

GenAI minus warp at t = 1: −5.8 mm on average; GenAI is higher in 2 of 17 vehicles (two-sided sign test p = 0.002).

Real pairs of the same 17 vehicles, for reference: mean prediction 328.4 mm, mean X20 300.6 mm, MAE 102.6 mm.

What the numbers say:

- For most vehicles the prediction rises with t (rho > 0 in 16 of 17 for warp only and 12 of 17 for warp + GenAI), but the link is weak: mean rho is 0.50 and 0.27.
- The rise is very small. From t = 0 to t = 1 the mean prediction moves by about 15 mm for warp only and about 10 mm for warp + GenAI, while the mean real X20 of these vehicles is about 300 mm.
- At t = 1 the GenAI images move the prediction less than the warp-only images: the mean is 5.8 mm lower, and the GenAI prediction is lower in 15 of 17 vehicles. At the lower levels the two kinds are close, and the fitted slopes are the same (0.24 and 0.25).
- At t = 0 the model sees the same undamaged photo twice and still predicts about 336 mm, above the mean real X20 of these vehicles (301 mm). We did not test why; one possible reason is that it never saw a pair without damage in training.
- The t = 1 images are not a stand-in for the real after photo: their mean prediction (351 and 345 mm) is above the mean prediction for the real pairs (328 mm).

So this model's response to the synthetic crush level is weak, and this check neither shows that the synthetic images help nor that they are useless. A real answer needs a model trained with them (variant C), compared per vehicle against variant A.

Limits: 17 vehicles, one seed, one frozen model. The head is trained on real pairs only, so the synthetic images are out of distribution for it. The synthetic images are all 1600 pixels wide while the real photos are 1400 to 1800 wide; the aspect ratios match and every image is resized to 448 before the network, so this should matter little, but it was not tested.

Per-vehicle values are private and are not in this repository.
