# Pilot notebooks

These are the diffusion pilots we ran before the main experiment, including the ones that failed.
They show what we tried, what went wrong, and why we changed direction. All outputs and images
were removed: each notebook downloads its photos from the public NHTSA site when you run it.

| Notebook | Method | Pair | Where it ran | Result |
| :-- | :-- | :-- | :-- | :-- |
| [01_sdxl_inpainting_ford_14127](01_sdxl_inpainting_ford_14127.ipynb) | SDXL inpainting, 3 attempts | Ford Maverick 14127 | Colab, T4 | Rejected: corner changed look, never moved back |
| [02_controlnet_canny_ford_14127](02_controlnet_canny_ford_14127.ipynb) | SD 1.5 inpainting + ControlNet Canny, then rear alignment | Ford Maverick 14127 | Colab, T4 | Rejected: target line drawn as a line, extra parts |
| [03_diffmorpher_ford_honda](03_diffmorpher_ford_honda.ipynb) | DiffMorpher between real before/after | Ford 14127, Honda Pilot 6978 | Kaggle, T4 | 0 of 6 frames accepted: wheels, body and barrier changed |

Both pairs belong to the development set. None of these notebooks touch the 30 locked test pairs,
and no generated image from them was used for training.

**What we learned.** A mask says *where* the model may paint, not *where* the part should move.
A hand-drawn target that does not come from the photo pair does not guarantee correct geometry, and
morphing the whole image changes parts that should stay fixed. A next attempt needs a pair aligned
on the rear, a front target we can check, local edits only, and an agreed screening rule.

## Running them

You need a GPU runtime (a free Colab or Kaggle T4 is enough). Run the cells in order.
Notebook 03 installs DiffMorpher into a separate Python 3.10 environment; if the session restarts,
run the setup cell again.
