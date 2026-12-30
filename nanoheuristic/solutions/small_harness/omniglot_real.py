"""Small+Harness (310 B): Moment-Deskewed Oriented HOG 1-NN on Real Omniglot 20-Way 1-Shot."""
import numpy as np
from nanoheuristic.primitives import deskew_glyph_hog


class OneShotClassifier:
    def predict_episode(self, support, queries):
        sf = np.stack([deskew_glyph_hog(s) for s in support])
        qf = np.stack([deskew_glyph_hog(q) for q in queries])
        return (qf @ sf.T).argmax(1)
