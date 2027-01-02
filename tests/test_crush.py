"""Quick checks that need no internet and no private photos."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from crush import GRADES, scenes
from crush.grader import Grader
from crush.measures import Comparison, count_answers, macro_f1
from crush.pictures import to_input, to_square

ROOT = Path(__file__).parents[1]
TABLES = ROOT / "results/tables"
SETS = ["A", "B", "C", "B_plus_C", "B_plus_B", "C3"]


def made_up_features(seed=0, n=60):
    g = np.random.default_rng(seed)
    grades = np.array(GRADES)[g.integers(0, 3, n)]
    numbers = g.normal(size=(n, 384))
    numbers[:, 0] += 4 * np.array([GRADES.index(x) for x in grades])
    return numbers, grades


def test_square_keeps_the_whole_photo():
    square = np.asarray(to_square(Image.new("RGB", (1024, 768), "white")))
    assert square.shape == (448, 448, 3)
    assert (square[56:392] == 255).all() and (square[:56] == 0).all() and (square[392:] == 0).all()
    assert to_input(Image.new("RGB", (768, 1024))).shape == (3, 448, 448)


def test_macro_f1_is_the_same_as_in_scikit_learn():
    from sklearn.metrics import f1_score

    g = np.random.default_rng(1)
    measured, answered = (np.array(GRADES)[g.integers(0, 3, 200)] for _ in range(2))
    assert macro_f1(count_answers(measured, answered)) == pytest.approx(f1_score(measured, answered, average="macro"))


def test_training_gives_the_same_model_every_time(tmp_path):
    numbers, grades = made_up_features()
    first, second = Grader.train(numbers, grades), Grader.train(numbers, grades)
    assert np.array_equal(first.weights, second.weights)
    first.save(tmp_path / "model.npz")
    assert np.array_equal(Grader.load(tmp_path / "model.npz").scores(numbers), first.scores(numbers))
    assert np.allclose(first.scores(numbers).sum(1), 1)


def test_same_answers_mean_no_difference():
    _, grades = made_up_features(n=50)
    rows = [{"car_id": str(i), "model": "m", "set": s, "seed": 0, "true_grade": x, "predicted_grade": x}
            for s in "BC" for i, x in enumerate(grades)]
    compared = Comparison(pd.DataFrame(rows), draws=200)
    assert compared.score["m", "B"] == 1
    assert compared.difference("m", "C", "B")["result"] == "no clear difference"


@pytest.mark.parametrize("name", SETS)
def test_saved_model_opens(name):
    grader = Grader.load(ROOT / f"models/{name}.npz")
    assert grader.weights.shape == (3, 384) and np.isfinite(grader.weights).all()


@pytest.mark.parametrize("name", ["B", "C"])
def test_scores_match_the_published_answers(name):
    """The macro-F1 in test_results.csv follows from the counts in test_confusion.csv."""
    counts = pd.read_csv(TABLES / "test_confusion.csv")
    counts = counts[counts["set"] == name][[f"answered_{grade}" for grade in GRADES]].to_numpy()
    results = pd.read_csv(TABLES / "test_results.csv")
    results = results[results["model"].str.startswith("1.") & (results["set"] == name)]
    assert counts.sum() == 71
    assert macro_f1(counts) == pytest.approx(results["macro_f1"].item(), abs=1e-5)


def test_car_pixels_do_not_change():
    """In daylight the inside of the car is exactly the photo, also after the scene is added."""
    photo = np.random.default_rng(0).integers(0, 255, (400, 700, 3), dtype=np.uint8)
    outline = np.zeros((400, 700), bool)
    outline[100:320, 60:640] = True
    car, soft, hard = scenes.place_car(photo, outline, "left side")
    picture = scenes.put_in_scene(np.full((768, 1024, 3), 120, np.uint8), car, soft, hard)
    inside = soft == 1
    assert inside.sum() > 100_000
    assert np.array_equal(picture[inside], car[inside])


def test_prompts_are_the_ones_in_the_notebooks():
    config = yaml.safe_load((ROOT / "configs/scene_prompts.yaml").read_text())

    def code(name):
        cells = json.loads((ROOT / "notebooks" / name).read_text())["cells"]
        return "".join("".join(cell["source"]) for cell in cells)

    first, third = code("13_make_street_pictures.ipynb"), code("18_crash_scenes.ipynb")
    for prompt in config["set_C"].values():
        assert prompt in first
    for words in [*config["set_C3"]["places"].values(), *config["set_C3"]["light"].values()]:
        assert words in third
    assert config["avoid"] in first
