# Sample photos

Six of the 71 test photos, so that the model can be tried without the private data. They were chosen after the test: one car of every grade that the models trained on B and C got right, and one that they got wrong. This is not a fair sample of how good the model is.

[`samples.csv`](samples.csv) holds the measured grade, the zone, the deepest crush in centimetres, and the answer of every model in the test.

```bash
python scripts/predict.py data/samples/*.jpg
```

Photos: [CISS](https://www.nhtsa.gov/crash-data-systems/crash-investigation-sampling-system), National Highway Traffic Safety Administration (NHTSA). The black boxes were already in the photos.
