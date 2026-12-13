# Previous Work – Literature Review

## 1. Research Comparison Table

| Title and Year | Research Task | Models or Methods | Datasets | Evaluation Metrics | Main Results | Limitations | Relationship to Our Project |
|---|---|---|---|---|---|---|---|
| **Rucoba et al. (2008)** – A Three-Dimensional Crush Measurement Methodology Using Two-Dimensional Photographs | Measure vehicle crush from 2D photographs. | Photogrammetry and 3D wireframe reconstruction. | Post-crash vehicle photographs. | Measurement accuracy and reliability. | Presented a methodology for measuring 3D vehicle crush from ordinary 2D photographs using geometric reconstruction. | Relies on geometric reconstruction rather than deep learning. | Motivated our first attempt to measure X20 geometrically; we dropped it because the bumper corner could not be clearly identified in any of 20 surveyed pairs. |
| **Hasija et al. (2025)** – A Hybrid Deep Learning Model for Predicting Delta-V from Real World Crash Images | Predict Delta-V from frontal crash images. | EfficientNetB5, vehicle metadata and regression. | 9,281 crash cases from CISS, NASS-CDS and CIREN. | RMSE, R² and prediction bias. | RMSE of 7.5 km/h versus 8.3 km/h for WinSMASH on 126 EDR test cases. | Requires additional vehicle data and does not directly estimate X20. | Supports deep learning and regression for predicting physical crash parameters. |
| **Strietzel et al. (2024)** – AI Scratching Your Car: Using Diffusion Models for Training Data Generation in Automotive Damage Detection | Address data scarcity in vehicle damage segmentation. | Stable Diffusion 2.1, ControlNet and U-Net. | 17,467 labelled real images and 10,000 synthetic images in the specific10k dataset. | F-score and IoU. | Approximately 25% relative IoU improvement for the deformation class on out-of-domain data using filtered synthetic augmentation. | Synthetic-to-real domain gap; no physical crush measurement in millimetres. | Supports controlled synthetic image generation to improve model generalisation. |

## 2. Conclusions and Project Decisions

- **Methods to reuse:** Deep learning regression and diffusion-based (ControlNet) synthetic image generation. Geometric measurement was tried and dropped (see Baselines).
- **Baselines:** Median of training labels (no image), ResNet-18 regression, and DINOv2 (Transformer) regression. No synthetic data is used in the baseline experiments. A geometric baseline from marked points was dropped: the bumper corner was not clearly visible in any of 20 surveyed training pairs, and alignment was limited to about ±30 pixels by viewpoint changes.
- **Dataset:** NHTSA crash-test database with paired pre-crash and post-crash side-view images and measured X20 values.
- **Evaluation metrics:** MAE (primary) and RMSE (secondary), both measured in millimetres.
- **Main experiment:** Compare three DINOv2 regression variants on the same held-out real crash tests: A (real only), B (real + background and lighting edits, same X20), and C (real + intermediate crush images used only for order). C is split into C-warp (geometric warp only) and C-GenAI (warp + diffusion), so the comparison isolates the contribution of GenAI.

## 3. Research Gap and Proposed Novelty

Unlike the reviewed studies, we aim to estimate X20 in millimetres: how far the left corner of the front bumper moved back relative to a rear reference point, from paired pre-crash and post-crash side-view images.

The main research question is whether synthetic intermediate crush images, used only to teach the order of crush (more crushed vs. less crushed, with no invented mm values), can reduce X20 prediction error on unseen real crash tests.

## 4. References

**[1] Rucoba et al. (2008).**

A Three-Dimensional Crush Measurement Methodology Using Two-Dimensional Photographs.

https://doi.org/10.4271/2008-01-0163

**[2] Hasija et al. (2025).**

A Hybrid Deep Learning Model for Predicting Delta-V from Real World Crash Images.

https://www.ircobi.org/wordpress/downloads/irc25/pdf-files/2517.pdf

**[3] Strietzel et al. (2024).**

AI Scratching Your Car: Using Diffusion Models for Training Data Generation in Automotive Damage Detection.

https://doi.org/10.58895/ksp/1000174496-18

Full paper:

https://publikationen.bibliothek.kit.edu/1000179067/157076139

Relevant results: Figure 2, page 213, and Generalizability, page 214.
