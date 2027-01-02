# Figures

| Figure | What it shows |
| :-- | :-- |
| [visual_abstract.jpg](visual_abstract.jpg) | The whole project in one picture |
| [grades.jpg](grades.jpg) | The three grades, with a real photo and the zones of SAE J224 |
| [training_sets.jpg](training_sets.jpg) | Four cars in the training sets A, B, C and C3 |
| [generation_problems.jpg](generation_problems.jpg) | Mistakes of the models that paint the scene, and a good picture |
| [data_counts.png](data_counts.png) | Number of cars in every grade |
| [model_attempts.png](model_attempts.png) | All the versions of the model, on validation |
| [test_scores.png](test_scores.png) | The test score of every training set, with its interval |
| [test_differences.png](test_differences.png) | The differences between the sets on the test |
| [test_confusion.png](test_confusion.png) | Which grades are confused with which |
| [validation_and_test.png](validation_and_test.png) | The same models on validation and on the test |
| [error_examples.jpg](error_examples.jpg) | Three cars that both models got wrong |

The charts (`.png`) are drawn from [`results/tables/`](../results/tables/) with `python scripts/make_figures.py`. The figures with photos (`.jpg`) were put together by hand from our private pictures.

**Photos.** Laboratory photos: NHTSA. Real crashes: CISS, NHTSA. The black boxes over faces and license plates were already in the CISS photos. Road photos in B: CC0. Scenes in C and C3: painted by [photo-background-generation](https://huggingface.co/yahoo-inc/photo-background-generation).
