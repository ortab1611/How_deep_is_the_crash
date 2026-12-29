# Data

The photos, the generated pictures and the answers for single cars are not in this repository. They are kept private.

| Set | Photos | Cars | Source |
| :-- | --: | --: | :-- |
| Training | 307 | 252 | Laboratory crash tests from the [NHTSA Vehicle Crash Test Database](https://www.nhtsa.gov/research-data/databases-and-software), and one car from MwRSF |
| Validation | 98 | 98 | Real crashes from NHTSA's [Crash Investigation Sampling System (CISS)](https://www.nhtsa.gov/crash-data-systems/crash-investigation-sampling-system), photographed after towing |
| Test | 72 | 72 | Real crashes from CISS, photographed at the scene. Closed until everything is locked |

The number of cars in each grade is in the [experiment plan](../docs/experiment-plan.md#4-data). In the training set, a car that was also photographed before its test counts as two cars, one of them light. There are 17 of these.

**Training pictures.** Every training photo gives one B picture and one C picture. Both have the same kind of scene (day, parking lot or night). The kinds of scene are shared out evenly inside every grade and photo angle, so that the background says nothing about the grade. The 18 road photos are free to use (CC0).

**No mixing.** Photos of real crashes are never used for training, and no crash appears in both validation and test.

The data of the first question, with photo pairs and measurements in millimetres, is described in [`early_stage/data/`](../early_stage/data/README.md).
