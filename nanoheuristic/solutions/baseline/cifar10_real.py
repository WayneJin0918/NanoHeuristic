"""Nano Baseline (198 B): Nearest RGB Class Centroid on Real CIFAR-10."""
import numpy as np


class Classifier:
    def fit(self, X, y):
        self.c = np.stack([X[y == k].mean(0).ravel() for k in range(10)])

    def predict(self, X):
        f = X.reshape(len(X), -1)
        return ((f[:, None] - self.c[None]) ** 2).sum(-1).argmin(1)
