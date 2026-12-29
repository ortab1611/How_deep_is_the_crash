# Previous Work – Literature Review

> Written for the first question of the project. The review for the current question is in [`docs/previous-work.md`](../../docs/previous-work.md).

## 1. Research Comparison Table

| Title and Year | Research Task | Models or Methods | Datasets | Evaluation Metrics | Main Results | Limitations | Relationship to Our Project |
|---|---|---|---|---|---|---|---|
| **Rucoba et al. (2008)** – A Three-Dimensional Crush Measurement Methodology Using Two-Dimensional Photographs | Measure vehicle crush from 2D photographs. | Photogrammetry and 3D wireframe reconstruction. | Post-crash vehicle photographs. | Measurement accuracy and reliability. | Presented a methodology for measuring 3D vehicle crush from ordinary 2D photographs using geometric reconstruction. | Relies on geometric reconstruction rather than deep learning. | Motivated our first attempt to measure X20 geometrically; we dropped it because the bumper corner could not be clearly identified in any of 20 surveyed pairs. |
| **Woolley et al. (1991)** – Determination of Vehicle Crush from Two Photographs and the Use of 3D Displacement Vectors in Accident Reconstruction | Measure 3D vehicle crush from ordinary (non-stereo) photographs. | Single-camera photogrammetry on two or more photos, with an undamaged exemplar vehicle as reference; crush shown as 3D displacement vectors. | Photographs of crashed vehicles (for example police photos) and exemplar vehicles. | Agreement with crush measured directly on the vehicle. | The method was useful for measuring three-dimensional crush when checked against actual measured crush. | Needs an exemplar vehicle and manual point matching; full text is paywalled (SAE), so details were checked from the abstract only. | Closest classic idea to ours: crush from two photos. We learn it from before/after pairs instead of matching points by hand. |
| **Hasija et al. (2025)** – A Hybrid Deep Learning Model for Predicting Delta-V from Real World Crash Images | Predict Delta-V from frontal crash images. | EfficientNetB5, vehicle metadata and regression. | 9,281 crash cases from CISS, NASS-CDS and CIREN. | RMSE, R² and prediction bias. | RMSE of 7.5 km/h versus 8.3 km/h for WinSMASH on 126 test cases with a measured EDR Delta-V. (The 6.38 km/h figure covers all 496 test cases, where some targets are model-estimated, so it is not the comparison to cite.) | Requires additional vehicle data and does not directly estimate X20. | Supports deep learning and regression for predicting physical crash parameters. |
| **Silver et al. (2022)** – Estimating Automobile Crash Characteristics from Images using Deep Learning | Predict Delta-V and the location of collision from vehicle images. | CNNs developed on images from crash simulation software, then a multi-task CNN for real collisions. | 108 simulated collision images; 310 real-world collision images. | MAE and MAPE for Delta-V; accuracy for location of collision. | MAE 3.41 km/h on simulated collisions (k-fold); MAE 4.19 km/h (MAPE 16.2%) on 310 real-world images, and 92% accuracy for location of collision. | Predicts Delta-V, not crush depth in millimetres; small real dataset. | Shows that simulated images can help a regression model on real crash photos, which is close to our synthetic-data question. |
| **Strietzel et al. (2024)** – AI Scratching Your Car: Using Diffusion Models for Training Data Generation in Automotive Damage Detection | Address data scarcity in vehicle damage segmentation. | Stable Diffusion 2.1, ControlNet and U-Net. | 17,467 labelled real images and 10,000 synthetic images in the specific10k dataset. | F-score and IoU. | About 25% relative IoU gain for the deformation class on out-of-domain data (250 images), using filtered synthetic augmentation (page 214 and Figure 2). | Synthetic-to-real domain gap; no physical crush measurement in millimetres. | Supports controlled synthetic image generation to improve model generalisation. |
| **Valach et al. (2026)** – From Wrecks to Wisdom: Recovering Crash Mechanics from Real-World Multi-View Photos | Predict crash descriptors from photos of real crashes, including the crush extent grade of the Collision Deformation Classification (CDC, 1 to 9). | SwinV2 image backbone on up to nine exterior views per case, joined by a transformer; one output head per target. | 17.5k real crash cases from CISS (15.2k training, 1.15k validation, 1.15k test). | For crush extent: accuracy, accuracy within one grade, MAE in grades. | Crush extent: 54.3% exact and 85.9% within one grade. Always guessing the most common grade gives 43.6% exact. | No synthetic images. Crush extent is trained as separate classes although the grades are ordered; the authors call it weakly observable. Preprint, no peer review stated. | The closest work we found to grading crush depth from photos. It trains on real crashes with several views per case; it does not test generated images. |
| **Trabucco et al. (2024)** – Effective Data Augmentation With Diffusion Models (DA-Fusion) | Improve image classifiers when few labelled images exist. | Edits real training images with a pretrained Stable Diffusion model. | Few-shot tasks from COCO and PASCAL VOC, and a weed recognition set (Leafy Spurge), among others. | Classification accuracy. | Up to about 5 percentage points over rotation and flip augmentation on PASCAL and COCO in the stricter test, where the diffusion model is made to forget the classes. | No explicit control over how an image changes. Classification only. | Supports editing real photos with diffusion to extend a small training set. We need more control, because the crush must not change by accident. |
| **Gong et al. (2022)** – RankSim: Ranking Similarity Regularization for Deep Imbalanced Regression | Improve regression when some label ranges are rare. | A training term that makes the order of neighbours in feature space match their order in label space. | IMDB-WIKI-DIR, AgeDB-DIR, STS-B-DIR. | Regression error and correlation on the benchmarks. | Better than earlier methods on the three benchmarks, and works together with them. | Needs a label for every sample; not tested on vehicles. | Shows that order can guide a regression model, the idea behind the midterm ranking plan. |

Also related: **CrashCar101** (Parslov et al., WACV 2024) renders 101,050 synthetic images of procedurally damaged 3D car models with part and damage labels; adding them to real data improved part segmentation on real photos. It labels damage regions and does not measure crush depth [6].

**CarDD** (Wang et al., 2023) is a public dataset of 4,000 car damage photos with more than 9,000 marked damages in six categories, such as dent, scratch and broken lamp. It says what kind of damage is visible and has no crush depth [10].

## 2. Conclusions and Project Decisions

- **Methods to reuse:** Deep learning regression and diffusion-based (ControlNet) synthetic image generation. Geometric measurement was tried and dropped (see Baselines).
- **Baselines:** Median of training labels (no image), ResNet-18 regression, and DINOv2 (Transformer) regression. No synthetic data is used in the baseline experiments. A geometric baseline from marked points was dropped: the bumper corner was not clearly visible in any of 20 surveyed training pairs, and alignment was limited to about ±30 pixels by viewpoint changes.
- **Dataset:** NHTSA crash-test database with paired pre-crash and post-crash side-view images and measured X20 values.
- **Evaluation metrics:** MAE (primary) and RMSE (secondary), both measured in millimetres.
- **Main experiment:** Compare four DINOv2 regression variants on the same held-out real crash tests: A (real only), B (real + background and lighting edits, same X20), and C (real + intermediate crush images used only for order). C is split into C-warp (geometric warp only) and C-GenAI (warp + diffusion), so the comparison isolates the contribution of GenAI.

## 3. Research Gap and Proposed Novelty

Unlike the reviewed studies, we aim to estimate X20 in millimetres: how far the left corner of the front bumper moved back relative to a rear reference point, from paired pre-crash and post-crash side-view images.

Valach et al. (2026), added after the midterm, predict a crush grade from real crash photos. The gap stated here is therefore about millimetres from a photo pair and about the effect of generated images, not about reading crush from photos in general.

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

**[4] Woolley et al. (1991).**

Determination of Vehicle Crush from Two Photographs and the Use of 3D Displacement Vectors in Accident Reconstruction. SAE Technical Paper 910118.

https://saemobilus.sae.org/papers/determination-vehicle-crush-two-photographs-use-3d-displacement-vectors-accident-reconstruction-910118

**[5] Silver et al. (2022).**

Estimating Automobile Crash Characteristics from Images using Deep Learning. The International FLAIRS Conference Proceedings, vol. 35.

**[6] Parslov et al. (2024).**

CrashCar101: Procedural Generation for Damage Assessment. WACV 2024.

https://openaccess.thecvf.com/content/WACV2024/papers/Parslov_CrashCar101_Procedural_Generation_for_Damage_Assessment_WACV_2024_paper.pdf

**[7] Valach et al. (2026).**

From Wrecks to Wisdom: Recovering Crash Mechanics from Real-World Multi-View Photos. arXiv:2609.39486. Crush extent results: Table 2.

https://arxiv.org/abs/2609.39486

**[8] Trabucco et al. (2024).**

Effective Data Augmentation With Diffusion Models. ICLR 2024. Results: Figure 6.

https://arxiv.org/abs/2302.07944

**[9] Gong et al. (2022).**

RankSim: Ranking Similarity Regularization for Deep Imbalanced Regression. ICML 2022, PMLR 162:7634-7649.

https://proceedings.mlr.press/v162/gong22a.html

**[10] Wang et al. (2023).**

CarDD: A New Dataset for Vision-Based Car Damage Detection. IEEE Transactions on Intelligent Transportation Systems, vol. 24, no. 7.

https://arxiv.org/abs/2211.00945
