# Midterm notebooks

The table lists the diffusion pilots we ran before the planned main experiment, including the ones that failed.
They show what we tried, what went wrong, and why we changed direction. All outputs and images
were removed: each notebook downloads its photos from the public NHTSA site when you run it.

| Notebook | Method | Pair | Where it ran | Result |
| :-- | :-- | :-- | :-- | :-- |
| [01_sdxl_inpainting_ford_14127](01_sdxl_inpainting_ford_14127.ipynb) | SDXL inpainting, 3 attempts | Ford Maverick 14127 | Colab, T4 | Rejected: corner changed look, never moved back |
| [02_controlnet_canny_ford_14127](02_controlnet_canny_ford_14127.ipynb) | SD 1.5 inpainting + ControlNet Canny, then rear alignment | Ford Maverick 14127 | Colab, T4 | Rejected: target line drawn as a line, extra parts |
| [03_diffmorpher_ford_honda](03_diffmorpher_ford_honda.ipynb) | DiffMorpher between real before/after | Ford 14127, Honda Pilot 6978 | Kaggle, T4 | 0 of 6 frames accepted: wheels, body and barrier changed |
| [04_warp_refine_sd15_controlnet](04_warp_refine_sd15_controlnet.ipynb) | Bumper pulled back from the wall (`early_stage/scripts/make_warp_intermediates.py`), then the opened hole filled by LaMa or SD 1.5 inpainting + ControlNet | Lexus GX 14394, Ford 14127 | Kaggle, T4 | Only t=0.25 plausible; wider holes get invented car parts (both fillers) |
| [05_genai_intermediates_pilot](05_genai_intermediates_pilot.ipynb) | Front kept at the wall and squeezed (`early_stage/scripts/warp_to_wall.py`), then SD 1.5 inpainting + ControlNet Canny + IP-Adapter (real AFTER as reference) redraws the front zone | Lexus GX 14394, Ford 14127 | Kaggle, T4 | Progressive damage, nothing invented outside the front zone; DINOv2 distance to the real AFTER drops more than with the warp alone (pilot, 2 cars) |
| [06_genai_17_cars_copy_check](06_genai_17_cars_copy_check.ipynb) | Same method on more cars: warp settings found automatically (Mask R-CNN + OWLv2) and checked by eye; GenAI with the same car's AFTER, another car's AFTER, or no reference | 17 training cars, 13 accepted | Kaggle, T4 | GenAI closer to the real AFTER than the warp alone for 12 of 13 cars, also in greyscale (not colour copying); most of the gain stays without a car-specific reference; damage still milder than real |
| [07_genai_fixes_17_cars](07_genai_fixes_17_cars.ipynb) | Notebook 06 with three fixes: front line corrected by hand where needed, the wheel moved as a whole in large crushes, and a redraw zone that grows upwards for the hood | The same 17 training cars, all accepted | Kaggle, T4 | On the 13 cars both runs accepted, a small change at t = 1: GenAI distance 0.185 to 0.180 in colour, 0.192 to 0.190 in greyscale (one seed). GenAI closer than the warp for 12 of 17 cars in colour, 13 of 17 in greyscale. One car (14427) has a wrong AFTER crop, so the midterm slides leave it out: 13 of 16 in greyscale |

Notebook 07 was run with hand corrections of the front line for 3 cars. The corrections are private, so `TIP_FIX` is empty in this copy and a new run will differ slightly.

Two notebooks analyse the data and the baselines:

| Notebook | What it does |
| :-- | :-- |
| [eda_analysis](eda_analysis.ipynb) | Range of X20, image checks, and a survey of how visible the bumper corner is |
| [error_analysis](error_analysis.ipynb) | Baseline errors on the 25 validation pairs, grouped by a cause labelled by eye |

All pairs belong to the training part of the development set. None of these notebooks touch the 30 locked test pairs,
and no generated image from them was used for training.

Notebooks 04–07 read a private Kaggle dataset built from training pairs with
`early_stage/scripts/make_warp_intermediates.py`, `early_stage/scripts/make_wall_dataset.py` or `early_stage/scripts/make_genai17_dataset.py` (it holds photos and values
derived from X20 labels, so it is never committed).

**What we learned.** A mask says *where* the model may paint, not *where* the part should move.
A hand-drawn target that does not come from the photo pair does not guarantee correct geometry, and
morphing the whole image changes parts that should stay fixed. A next attempt needs a pair aligned
on the rear, a front target we can check, local edits only, and an agreed screening rule.

**Where this led (04–06).** Filling a hole next to the car is too open: the model continues the car.
Keeping the front at the wall avoids the hole. The warp then fixes the shape, and so the crush order,
by construction, and the diffusion model only draws how that level of crush looks. The warp alone
is the control condition for the main experiment. Notebook 06 repeats this on 13 cars and adds two controls (another car's reference, no reference) to check what the diffusion step contributes.

## Running them

You need a GPU runtime (a free Colab or Kaggle T4 is enough). Run the cells in order.
Notebook 03 installs DiffMorpher into a separate Python 3.10 environment; if the session restarts,
run the setup cell again.
