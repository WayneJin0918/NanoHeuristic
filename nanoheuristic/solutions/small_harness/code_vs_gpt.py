"""Evolved Small-Model Harness Solution: Order-4 Backoff N-Gram Byte Predictor vs Causal GPT."""

from __future__ import annotations

from nanoheuristic.primitives import kneser_ney_ppm_copy_predict, kneser_ney_ppm_fit

PARAMS = {"max_order": 4, "disc": 0.70}


class SequencePredictor:
    def fit(self, train_bytes) -> None:
        self.m = kneser_ney_ppm_fit(train_bytes, max_order=int(PARAMS["max_order"]))

    def predict_next(self, contexts):
        return kneser_ney_ppm_copy_predict(contexts, self.m, disc=PARAMS["disc"], use_copy=False, use_indent=True)
