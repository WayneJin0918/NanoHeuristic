"""Small-Model Harness (~20 SLOC, verified moment-whitened glyph HOG + AutoTuner) for vision_oneshot."""

import numpy as np

from nanoheuristic.primitives import deskew_glyph_hog

PARAMS = {"temp": 1.0}


class OneShotClassifier:
    def predict_episode(self, support: np.ndarray, queries: np.ndarray) -> np.ndarray:
        s_feat = np.stack([deskew_glyph_hog(im) for im in support], axis=0)
        q_feat = np.stack([deskew_glyph_hog(im) for im in queries], axis=0)
        return np.argmax((q_feat @ s_feat.T) * PARAMS["temp"], axis=1)
