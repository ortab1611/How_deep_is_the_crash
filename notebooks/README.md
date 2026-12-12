# Pilot notebooks

These are the diffusion pilots we ran before the main experiment, including the ones that failed.
They show what we tried, what went wrong, and why we changed direction. All outputs and images
were removed: each notebook downloads its photos from the public NHTSA site when you run it.

| Notebook | Method | Pair | Where it ran | Result |
| :-- | :-- | :-- | :-- | :-- |
| [01_sdxl_inpainting_ford_14127](01_sdxl_inpainting_ford_14127.ipynb) | SDXL inpainting, 3 attempts | Ford Maverick 14127 | Colab, T4 | Rejected: corner changed look, never moved back |
| [02_controlnet_canny_ford_14127](02_controlnet_canny_ford_14127.ipynb) | SD 1.5 inpainting + ControlNet Canny, then rear alignment | Ford Maverick 14127 | Colab, T4 | Rejected: target line drawn as a line, extra parts |
| [03_diffmorpher_ford_honda](03_diffmorpher_ford_honda.ipynb) | DiffMorpher between real before/after | Ford 14127, Honda Pilot 6978 | Kaggle, T4 | 0 of 6 frames accepted: wheels, body and barrier changed |
| [04_warp_refine_sd15_controlnet](04_warp_refine_sd15_controlnet.ipynb) | Bumper pulled back from the wall (`scripts/make_warp_intermediates.py`), then the opened hole filled by LaMa or SD 1.5 inpainting + ControlNet | Lexus GX 14394, Ford 14127 | Kaggle, T4 | Only t=0.25 plausible; wider holes get invented car parts (both fillers) |
| [05_genai_intermediates_pilot](05_genai_intermediates_pilot.ipynb) | Front kept at the wall and squeezed (`scripts/warp_to_wall.py`), then SD 1.5 inpainting + ControlNet Canny + IP-Adapter (real AFTER as reference) redraws the front zone | Lexus GX 14394, Ford 14127 | Kaggle, T4 | Progressive damage, nothing invented outside the front zone; DINOv2 distance to the real AFTER drops more than with the warp alone (pilot, 2 cars) |

Both pairs belong to the development set. None of these notebooks touch the 30 locked test pairs,
and no generated image from them was used for training.

Notebooks 04 and 05 read a private Kaggle dataset built from training pairs with
`scripts/make_warp_intermediates.py` or `scripts/make_wall_dataset.py` (it holds photos and values
derived from X20 labels, so it is never committed).

**What we learned.** A mask says *where* the model may paint, not *where* the part should move.
A hand-drawn target that does not come from the photo pair does not guarantee correct geometry, and
morphing the whole image changes parts that should stay fixed. A next attempt needs a pair aligned
on the rear, a front target we can check, local edits only, and an agreed screening rule.

**Where this led (04, 05).** Filling a hole next to the car is too open: the model continues the car.
Keeping the front at the wall avoids the hole. The warp then fixes the shape, and so the crush order,
by construction, and the diffusion model only draws how that level of crush looks. The warp alone
is the control condition for the main experiment.

## Running them

You need a GPU runtime (a free Colab or Kaggle T4 is enough). Run the cells in order.
Notebook 03 installs DiffMorpher into a separate Python 3.10 environment; if the session restarts,
run the setup cell again.
