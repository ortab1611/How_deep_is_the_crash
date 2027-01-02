# Data

![Number of cars in every grade](../visuals/data_counts.png)

| Set | Photos | Cars | Source |
| :-- | --: | --: | :-- |
| Training | 307 | 252 | Laboratory crash tests from the [NHTSA Vehicle Crash Test Database](https://www.nhtsa.gov/research-data/databases-and-software), and one car from MwRSF |
| Validation | 98 | 98 | Real crashes from NHTSA's [Crash Investigation Sampling System (CISS)](https://www.nhtsa.gov/crash-data-systems/crash-investigation-sampling-system), photographed after towing |
| Test | 71 | 71 | Real crashes from CISS, photographed at the scene. Opened once, on 31 December 2026 |

In the training set, a car that was also photographed before its test counts as two cars, one of them light. There are 17 of these.

**What is here.** Six [sample photos](samples/README.md). The full photo sets, the generated pictures and the answers for single cars are kept private.

## Where the grades come from

| Set | How the grade was found |
| :-- | :-- |
| Training | The crush measured in the crash test, divided by the length of the car's front from the Canadian Vehicle Specifications, gives the zone |
| Validation and test | The crash investigators of CISS recorded the zone (the last digit of the CDC code) |

The zones and the grades are explained in the [experiment plan](../docs/experiment-plan.md#3-damage-grades).

## Rules

- **No mixing.** Photos of real crashes are never used for training, and no crash appears in both validation and test.
- **The background says nothing about the grade.** Every training photo gives one B picture and one C picture, both with the same kind of scene. In every grade and photo angle, half of the scenes are in daylight, a quarter are parking lots and a quarter are at night. The 18 road photos are shared out evenly too.
- **Every picture was checked by eye.** Four training photos and one validation photo were removed. The reasons are in the [plan](../docs/experiment-plan.md#10-changes).

## Format

The scripts read a folder with pictures and a table next to them. Put it under `data/`, which git ignores.

| Column | Meaning |
| :-- | :-- |
| `file` | Name of the picture |
| `car_id` | The car |
| `source` | The kind of picture: A, B, B2 (a second road), C or C3. Only for training |
| `grade` | light, moderate or severe |

## Licenses and limits

- The photos of NHTSA and CISS are published by the US government, which asks to be named as the source. The 18 road photos are CC0.
- Some training cars are close to the border between two grades, so their grade is less certain.
- CISS covers crashes in the United States where a vehicle was towed away.
- We chose the real photos for quality and left out night photos. We also added light cars, so the sets do not show how common each grade is on the road.

The data of the first question, with photo pairs and measurements in millimetres, is described in [`early_stage/data/`](../early_stage/data/README.md).
