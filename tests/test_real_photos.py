"""The saved models must give the recorded answers on the six sample photos. Downloads DINOv2-small."""

from pathlib import Path

import pandas as pd
import pytest

from crush.grader import Grader

ROOT = Path(__file__).parents[1]
SAMPLES = ROOT / "data/samples"


@pytest.mark.download
def test_sample_photos_get_the_recorded_answers():
    from crush.backbone import Backbone

    table = pd.read_csv(SAMPLES / "samples.csv")
    numbers = Backbone().describe(SAMPLES / name for name in table["file"])
    for column in table.columns[table.columns.str.startswith("answer_")]:
        answers = Grader.load(ROOT / f"models/{column.removeprefix('answer_')}.npz").grade(numbers)
        assert answers == table[column].tolist(), column
