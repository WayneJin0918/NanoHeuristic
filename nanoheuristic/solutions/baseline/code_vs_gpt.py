import numpy as np


class SequencePredictor:
    def fit(self, train_bytes: np.ndarray) -> None:
        bg = np.zeros((128, 128), dtype=np.int32)
        np.add.at(bg, (train_bytes[:-1] & 127, train_bytes[1:] & 127), 1)
        self.top = bg.argmax(axis=1).astype(np.uint8)

    def predict_next(self, contexts: np.ndarray) -> np.ndarray:
        return self.top[contexts[:, -1] & 127]
