"""Small+Harness (385 B): ZCA-Whitened Natural Patch Pyramid + Poly-KRR on Real CIFAR-10."""
from nanoheuristic.primitives import zca_patch_krr_fit, zca_patch_krr_predict

PARAMS = {"n_filters": 384, "reg": 0.24}


class Classifier:
    def fit(self, X, y):
        self.m = zca_patch_krr_fit(X, y, n_filters=int(PARAMS["n_filters"]), k=6, reg=PARAMS["reg"], power=3)

    def predict(self, X):
        return zca_patch_krr_predict(X, self.m)
