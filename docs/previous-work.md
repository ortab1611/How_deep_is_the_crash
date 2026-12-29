# Previous work

Papers behind the current question. The longer review for the first question of the project is in [`early_stage/docs/previous-work.md`](../early_stage/docs/previous-work.md).

| Paper | What it does | How it relates to us |
| :-- | :-- | :-- |
| **Valach et al. (2026)**, From Wrecks to Wisdom [1] | Predicts crash descriptors, including the CDC crush extent, from up to nine photos of each real crash. Trained on 15.2k CISS cases. Finds the exact extent in 54.3% of the cases; always guessing the most common one gives 43.6% | The closest work we found. It learns from real crashes and uses no synthetic images. It has more grades than we do, so the numbers cannot be compared directly, but it shows that crush depth is hard to see in photos |
| **Dwibedi et al. (2017)**, Cut, Paste and Learn [2] | Trains object detectors on objects that were cut out and pasted onto random backgrounds | The idea behind our version B |
| **Eshratifar et al. (2024)**, Salient Object-Aware Background Generation [3] | A diffusion model that paints a background around an object. It is made to avoid a common problem, where the model extends the object itself | The model we use for version C |
| **Strietzel et al. (2024)**, AI Scratching Your Car [4] | Adds diffusion-generated images to the training of a car damage segmentation model; about 25% relative gain for deformation on data from another source | Generated images can help on photos that look different from the training photos |
| **Trabucco et al. (2024)**, DA-Fusion [5] | Edits training images with a diffusion model to improve classifiers that have few images | Also adds generated images to a small training set, but does not control what changes. We keep the pixels of the car |
| **Silver et al. (2022)** [6] | Predicts Delta-V from crash images, starting from simulated collisions and moving to 310 real ones | Also goes from controlled images to real crashes |

**The gap.** None of these papers compares pasted and generated scenes as training data for grading crush depth. This is what we test.

## References

1. https://arxiv.org/abs/2609.39486
2. https://arxiv.org/abs/1708.01642
3. https://arxiv.org/abs/2404.10157
4. https://doi.org/10.58895/ksp/1000174496-18
5. https://arxiv.org/abs/2302.07944
6. Estimating Automobile Crash Characteristics from Images using Deep Learning. The International FLAIRS Conference Proceedings, vol. 35, 2022
