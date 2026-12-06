# Experiment plan

This document describes planned work, not final results.

1. **Split first.** Group by vehicle model family before training or generation. Within the development set, reserve grouped validation data for model choices. Neither validation inputs in a given run nor the locked test inputs may be used to generate training images.
2. **Screen synthetic images.** Appearance edits must preserve the vehicle, view and crush geometry. For intermediate states, align on a stable rear reference and compare the left front bumper position. Exclude ambiguous or obscured pairs; do not assign synthetic states millimetre labels.
3. **Train comparably.** Use a shared pretrained DINOv2 encoder on both images and train a regression head. Start with the encoder frozen. Compare A, B and C under a comparable training budget. C combines real-pair regression error and weighted ordering error from two screened states relative to the same before photo. Tune on development data only.
4. **Evaluate on real images.** Compare runs on the same 30 locked tests using MAE, secondary RMSE, and a training-set median baseline. Use the same three seeds across variants, report paired differences and uncertainty, and inspect the largest errors. Distinguish a measurable gain from a practically useful one.

## Milestones

- [x] Curate report-labelled pairs and define the locked split.
- [x] Complete preliminary feasibility pilots and proposal slides.
- [ ] Run a dedicated diffusion pilot and establish the acceptance gate.
- [ ] Train and compare A, B and C on development data.
- [ ] Evaluate once the protocol is locked and document the results.

The historical pilot is described in the presentation appendix; its results are not fresh evaluation results.
