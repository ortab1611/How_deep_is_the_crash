# Models

One small file for every training set. These are the models that were locked on 31 December 2026 and used in the test.

| File | Trained on | Pictures | Validation macro-F1 | Test macro-F1 |
| :-- | :-- | --: | --: | --: |
| [`A.npz`](A.npz) | The original laboratory photos | 307 | 0.481 | 0.517 |
| [`B.npz`](B.npz) | Cars pasted on real roads | 307 | 0.614 | 0.558 |
| [`C.npz`](C.npz) | Cars in generated scenes | 307 | 0.542 | 0.600 |
| [`B_plus_C.npz`](B_plus_C.npz) | Both | 614 | 0.550 | 0.556 |
| [`B_plus_B.npz`](B_plus_B.npz) | Two real roads for every car | 614 | 0.560 | 0.556 |
| [`C3.npz`](C3.npz) | Generated places where crashes happen | 307 | 0.537 | 0.525 |

**What is in a file.** The trained part only: the mean and the scale of the 384 numbers, and the weights and bias of one linear layer. That is why each file is only 16 KB. DINOv2-small is downloaded from [Hugging Face](https://huggingface.co/facebook/dinov2-small) and is used as it is.

```python
from crush.backbone import Backbone
from crush.grader import Grader

numbers = Backbone().describe(["my_photo.jpg"])
print(Grader.load("models/B.npz").grade(numbers))
```

**Input.** One photo that shows the front of one car after a frontal crash, in daylight.

**Output.** `light`, `moderate` or `severe`, and a score for every grade. The scores add up to 1, but they were not checked as probabilities.

**Which one to use.** The test showed no clear difference between them. The scripts use B unless you choose another one.

**Do not use them for real decisions.** They are wrong on about four cars out of ten in the test. They were not tested on crashes from the side or from behind, on night photos, or on photos without damage.
