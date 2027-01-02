"""Macro-F1, and its 95% interval from drawing the cars again."""

import numpy as np
import pandas as pd

from . import GRADES


def count_answers(measured, answered):
    """A 3 x 3 table: a row for the measured grade, a column for the answer."""
    table = np.zeros((3, 3), dtype=int)
    for m, a in zip(measured, answered):
        table[GRADES.index(m), GRADES.index(a)] += 1
    return table


def macro_f1(table):
    """The average F1 of the three grades. `table` has the shape (..., 3, 3)."""
    table = np.asarray(table, dtype=float)
    right = np.diagonal(table, axis1=-2, axis2=-1)
    total = table.sum(-1) + table.sum(-2)
    return np.divide(2 * right, total, out=np.zeros_like(right), where=total > 0).mean(-1)


def found(table):
    """The share of the cars of every grade that the model finds (recall)."""
    table = np.asarray(table, dtype=float)
    return np.diagonal(table) / table.sum(1)


class Comparison:
    """Scores several models on the same cars.

    `answers` has one row for each photo and model, with the columns
    car_id, model, set, seed, true_grade and predicted_grade.
    """

    def __init__(self, answers, draws=10_000, seed=0):
        cars = sorted(answers["car_id"].unique())
        times = np.random.default_rng(seed).multinomial(len(cars), np.full(len(cars), 1 / len(cars)), size=draws)
        self.score, self.drawn, rows = {}, {}, []
        for (model, name), part in answers.groupby(["model", "set"], sort=False):
            scores, drawn, shares = [], [], []
            for _, one in part.groupby("seed"):
                one = one.set_index("car_id").loc[cars]
                place = one["true_grade"].map(GRADES.index) * 3 + one["predicted_grade"].map(GRADES.index)
                cells = np.eye(9)[place.to_numpy()]
                scores.append(macro_f1(cells.sum(0).reshape(3, 3)))
                drawn.append(macro_f1((times @ cells).reshape(-1, 3, 3)))
                shares.append(found(cells.sum(0).reshape(3, 3)))
            self.score[model, name] = np.mean(scores)
            self.drawn[model, name] = np.mean(drawn, axis=0)
            low, high = np.percentile(self.drawn[model, name], [2.5, 97.5])
            rows.append({"model": model, "set": name, "macro_f1": np.mean(scores), "low": low, "high": high,
                         **{f"recall_{g}": s for g, s in zip(GRADES, np.mean(shares, axis=0))}})
        self.table = pd.DataFrame(rows)

    def difference(self, model, first, second):
        """Macro-F1 of `first` minus `second`, drawn on the same cars."""
        low, high = np.percentile(self.drawn[model, first] - self.drawn[model, second], [2.5, 97.5])
        result = "no clear difference" if low <= 0 <= high else f"{first if low > 0 else second} is better"
        return {"model": model, "comparison": f"{first} minus {second}",
                "difference": self.score[model, first] - self.score[model, second], "low": low, "high": high, "result": result}
