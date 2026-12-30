"""Nano Baseline (165 B): Raw Pixel L2 1-NN on Real Omniglot 20-Way 1-Shot."""
import numpy as np


class OneShotClassifier:
    def predict_episode(self, support, queries):
        s, q = support.reshape(20, -1), queries.reshape(len(queries), -1)
        return ((q[:, None] - s[None]) ** 2).sum(-1).argmin(1)
