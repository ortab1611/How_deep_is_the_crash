# Notebooks

The notebooks are the record of the work: each one is the code that made the pictures or the results at that step. The final method is also written as a small Python package in [`src/crush/`](../src/crush/), which is easier to read and to run. The steps are explained in [the pipeline](../docs/pipeline.md).

They run in this order. The numbers continue from the notebooks of the [early stage](../early_stage/README.md), 01 to 11.

| Notebook | What it does |
| :-- | :-- |
| [12_cut_out_all_cars](12_cut_out_all_cars.ipynb) | Cuts the car out of every crash-test photo with YOLO and SAM |
| [13_make_street_pictures](13_make_street_pictures.ipynb) | Makes one B picture (real road photo) and one C picture ([generated scene](https://arxiv.org/abs/2404.10157)) of every car |
| [13b_finish_street_pictures](13b_finish_street_pictures.ipynb) | Paints the pictures that failed the check again, leaves out unusable photos, and joins everything |
| [13c_more_training_sets](13c_more_training_sets.ipynb) | Makes a second B picture of every car on another road, and set A from the original photos |
| [14_train_damage_grade](14_train_damage_grade.ipynb) | Trains DINOv2-small on B, C and B+C, and measures it on real crashes |
| [14b_improvement_round](14b_improvement_round.ipynb) | The improvement round: larger cars in the training pictures, and the sets A and B+B |
| [14d_simple_model](14d_simple_model.ipynb) | A simpler model: DINOv2 is not trained, only one linear layer with strong regularization |
| [14c_more_attempts](14c_more_attempts.ipynb) | Two changes to the simple model of notebook 14d: teaching the order of the grades, and the larger DINOv2-base |
| [15_compare_sets](15_compare_sets.ipynb) | Compares the sets with a 95% bootstrap interval |
| [16_zero_shot](16_zero_shot.ipynb) | A reference point: CLIP grades the damage without any training |
| [17_newer_scene_model_trial](17_newer_scene_model_trial.ipynb) | A trial on 10 cars: a newer model, [FLUX.1 Fill](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), paints the street (set C2). The trial failed, so the full set was not made |
| [18_crash_scenes](18_crash_scenes.ipynb) | Set C3: the model of version C paints the cars in places where crashes happen, first a trial on 10 cars |
| [19_train_on_C3](19_train_on_C3.ipynb) | Trains the kept model once on C3 and compares it with B and C on validation |
| [20_test](20_test.ipynb) | The test. It first checks all the saved models without the test photos, and then opens the test once |
| [21_try_it](21_try_it.ipynb) | Try the model on six real crashes or on your own photo ([open in Colab](https://colab.research.google.com/github/ortab1611/How_deep_is_the_crash/blob/main/notebooks/21_try_it.ipynb)) |

**Checked by eye.** We looked at every cut-out and every training picture. The automatic check in notebook 13 finds many of the pictures where the model added something to the car, but not all of them.

**Where they run.** Notebooks 12, 13 and 13b need a GPU on Kaggle or Colab. Notebooks 14 and 14b need any GPU, also a Mac with Apple silicon. Notebooks 13c, 14c, 14d, 15, 16 and 21 need no GPU. Notebooks 18 and 20 need a GPU on Colab. Notebook 17 needs a Mac with Apple silicon and a Python environment of its own.

All notebooks are stored without outputs, because the outputs show private photos.
