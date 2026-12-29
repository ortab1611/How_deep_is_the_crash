# Experiment plan (midterm stage)

This is the plan as it stood at the midterm. The training experiment in steps 3 and 4 was not run; see the [midterm summary](../README.md) for why.

1. **Split first.** Group by vehicle model family before training or generation. Within the development set, reserve grouped validation data for model choices. Neither validation inputs in a given run nor the locked test inputs may be used to generate training images.
2. **Generate and screen synthetic images.** Appearance edits (B) must preserve the vehicle, view and crush geometry. Intermediate states (C) come from training vehicles only and are built in two steps. First, a geometric warp keeps the front at the barrier and shortens the front of the car by a fraction t of its full crush (t = 0.25, 0.5, 0.75, 1). Its full size comes from the training X20 and the vehicle length in the before photo. Second, a diffusion model (Stable Diffusion 1.5 inpainting, guided by ControlNet edges and an IP-Adapter reference from the same vehicle's real after photo) repaints only the front region as crash damage. Everything outside the front region is copied back from the warp, so the crush order holds by construction. Each vehicle's warp is checked by eye; vehicles whose warp looks wrong are excluded and counted. Synthetic states get no millimetre labels.
   - **C-warp:** the warped states only. This is the control.
   - **C-GenAI:** the same states after the diffusion step. Comparing C-GenAI with C-warp isolates what the generated damage adds.
3. **Train comparably.** Use a shared pretrained DINOv2 encoder on both images and train a regression head. Start with the encoder frozen. Compare A, B, C-warp and C-GenAI under a comparable training budget. C combines real-pair regression error and weighted ordering error from two screened states relative to the same before photo. Tune on development data only.
4. **Evaluate on real images.** Develop and compare on the 125 development pairs (100 → 25 and 5 family-grouped folds). Frozen ResNet-18 and DINOv2 features with a ridge head are the model baselines. Then compare runs once on the same 30 locked tests using MAE, secondary RMSE, and a training-set median baseline. Use the same three seeds across variants, report paired differences and uncertainty, and inspect the largest errors. Distinguish a measurable gain from a practically useful one.

## Milestones

- [x] Curate report-labelled pairs and define the locked split.
- [x] Complete preliminary feasibility pilots and proposal slides.
- [x] Explore the development data and set the median baseline (MAE 143.2 mm on validation; 136.9 ± 28.3 mm over 5 folds).
- [x] Run a generation pilot on 2 training vehicles (warp to barrier + diffusion repaint).
- [x] Frozen-feature baselines: DINOv2-small MAE 98.2 ± 9.6 mm, ResNet-18 103.3 ± 10.6 mm over 5 folds ([results](../results/baselines.md)).
- [ ] Generate intermediate states for the training vehicles, with a control for colour or lighting copying.
- [ ] Train and compare A, B, C-warp and C-GenAI on development data.
- [ ] Evaluate once the protocol is locked and document the results.

The historical pilot is described in the presentation appendix; its results are not fresh evaluation results.
