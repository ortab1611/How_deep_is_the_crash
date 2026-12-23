# Notebooks after the midterm

Pilots for the direction we are considering after the midterm feedback: put a crash-test car into a street scene without changing its damage. The direction is not final. Notebooks 01 to 07 are in [`midterm/notebooks/`](../midterm/notebooks/README.md).

The pilots use photos of training cars after the crash. Notebooks 08 and 09 use the front-corner view of one car (2018 Chevrolet Equinox, NHTSA test 10149), notebook 10 the same view of ten cars, and notebook 11 the side and front views of five more. The original car pixels are pasted back in every result. Nothing was trained.

| Notebook | What it tries | Result, judged by eye |
| :-- | :-- | :-- |
| [08_street_scene_one_car](08_street_scene_one_car.ipynb) | Cut the car out (Mask R-CNN + SAM), then paste it on a real road photo, or let SDXL inpainting paint the scene or a strip around the car | The cut-out is clean. Plain pasting looks like a sticker. SDXL scenes look convincing, but in 3 of 3 it painted extra crumpled metal behind and beside the hood. The strip version leaves a grey halo |
| [09_street_scene_no_added_damage](09_street_scene_no_added_damage.ipynb) | Way 1: a diffusion model trained not to extend the object ([Eshratifar et al., 2024](https://arxiv.org/abs/2404.10157)). Way 2: SDXL repaints an empty road, then the car is pasted with a shadow drawn by code | No added metal in 6 of 6 pictures of way 1 and 3 of 3 of way 2. Way 1 gives more varied scenes; its rain looks exaggerated. Way 2 stays close to the source photo, and its night is not dark |
| [10_street_scene_ten_cars](10_street_scene_ten_cars.ipynb) | Way 1 of notebook 09 on ten different training cars, three scenes each, next to plain pasting. Both get the same drawn shadow | The crushed front is complete in all 10 cut-outs (one box was set by hand). 25 of 30 generated pictures add nothing to the car. In the other 5 the model added something small: a dark piece at the bumper, a faint shape behind the hood (2 cars), a strip under the bumper, and a side mirror |
| [11_street_scene_side_and_front](11_street_scene_side_and_front.ipynb) | The method of notebook 10 on right-side and front views of five other training cars. Pictures with 0.2% or more added area are painted again | **Side: 5 of 5 cars passed.** The cut-outs follow the crushed front and leave the wall out. **Front: 1 of 5 passed.** One cut-out included laboratory railings, one car got the windshield of another car behind its hood and once floated in the sky, and two had a small dark piece at or under the bumper |

**Known limits.** Judged by eye by one reviewer. The prompts and the hand-set box of notebook 10 were tuned on the same ten cars, so its numbers are not a test on new cars. The laboratory stickers and tape are still on the cars.

**The automatic check.** It missed one of three pictures with added metal in notebook 09. In notebook 10, all 5 pictures with an addition scored 0.2% or more, together with 1 clean picture; the other 24 scored 0.1% or less. A cut-off at 0.2% was chosen after seeing these results. Notebook 11 tried it on other cars, and it was not enough: it caught several real additions, but gave 0.0% to the picture with the extra windshield, and it does not look below the bumper. Every picture still has to be looked at.

The notebooks run on Kaggle with a T4 GPU and Internet on. They download the photos themselves and are stored here without outputs.
