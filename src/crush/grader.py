"""The trained part of the model: scale the 384 numbers, then one linear layer."""

import warnings

import numpy as np

from . import GRADES

STRENGTH = 0.003      # C of the logistic regression. Smaller = stronger regularization


class Grader:
    def __init__(self, mean, scale, weights, bias):
        self.mean, self.scale, self.weights, self.bias = mean, scale, weights, bias

    @classmethod
    def train(cls, numbers, grades, strength=STRENGTH):
        """Fit on the numbers of the training pictures. There is no randomness, so every run gives the same model."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(numbers)
        labels = [GRADES.index(grade) for grade in grades]
        layer = LogisticRegression(C=strength, class_weight="balanced", max_iter=3000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)      # newer versions of scikit-learn are renaming C
            layer.fit(scaler.transform(numbers), labels)
        return cls(scaler.mean_, scaler.scale_, layer.coef_, layer.intercept_)

    @classmethod
    def load(cls, file):
        with np.load(file) as saved:
            return cls(*(saved[name] for name in ("mean", "scale", "weights", "bias")))

    def save(self, file):
        np.savez(file, mean=self.mean, scale=self.scale, weights=self.weights, bias=self.bias)

    def scores(self, numbers):
        """The model's score for every grade, between 0 and 1. The three add up to 1."""
        values = ((numbers - self.mean) / self.scale) @ self.weights.T + self.bias
        values = np.exp(values - values.max(axis=1, keepdims=True))
        return values / values.sum(axis=1, keepdims=True)

    def grade(self, numbers):
        return [GRADES[i] for i in self.scores(numbers).argmax(axis=1)]
