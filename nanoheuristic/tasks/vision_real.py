"""Real Zero-Gradient Visual Recognition vs. Trained PyTorch ConvNets (`track = "vision"`, 3 Real Datasets).

Directly inspired by Jiayi Weng (@trinkle23897), "Beating Neural Nets with Code"
(https://trinkle23897.github.io/beating-neural-nets/ | https://github.com/Trinkle23897/beating-neural-nets):
1. `cifar10_real`  — Real CIFAR-10 32x32 RGB natural photos (clean test + CIFAR-10-C camera/impulse sensor shift)
                     vs. 256,362-param 4-Layer BatchNorm ConvNet (`1.00 MB` weights)
2. `fmnist_real`   — Real Fashion-MNIST 28x28 apparel images (clean test + directional lighting/speckle shift)
                     vs. 421,834-param BatchNorm ConvNet (`1.65 MB` weights)
3. `omniglot_real` — Real Omniglot 20-way 1-shot handwritten world alphabets (659 scripts, writer slant/stroke OOD)
                     vs. 111,936-param 4-Block Episodic Prototypical ConvNet (`437 KB` weights)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

_PACK_PATH = Path(__file__).resolve().parents[1] / "data" / "real_vision_packs.npz"
_PACK_CACHE: dict[str, np.ndarray] | None = None

CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
FMNIST_CLASSES = ("t-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot")


def _pack() -> dict[str, np.ndarray]:
    global _PACK_CACHE
    if _PACK_CACHE is None:
        with np.load(_PACK_PATH) as z:
            _PACK_CACHE = {k: z[k] for k in z.files}
    return _PACK_CACHE


@register_task
class Cifar10RealTask(BaseTask):
    name = "cifar10_real"
    track = "vision"
    domain = "Real CIFAR-10 Natural Photos vs 256K-Param ConvNet"
    policy_class = "Classifier"
    target_latency_ms = 2.5
    interface_hint = (
        "Define `class Classifier` with `fit(self, X_train, y_train)` and `predict(self, X) -> np.ndarray`. "
        "`X_train` is (3000, 32, 32, 3) float32 in [0, 1] (real CIFAR-10 RGB photos), `y_train` in 0..9. "
        "OOD (`CIFAR-10-C`) introduces camera illumination tint, contrast shift & 4% sensor impulse noise."
    )
    kit = (
        "HeuristicKit [Real CIFAR-10 Zero-NN — Coates-ZCA + HOG + Jiayi Co-Occurrence]:\n"
        "1. Despike sensor impulse noise with a 3x3 spatial median filter before computing gradients or patches.\n"
        "2. Apply global per-image brightness/contrast normalization (preserving relative RGB color ratios) + "
        "ZCA-whitened 6x6 natural patch dictionary with soft-triangle activation & quadrant spatial pyramid pooling.\n"
        "3. Concatenate oriented gradient histograms (HOG) + solve closed-form Polynomial Kernel Ridge `(1 + K)^3` "
        "+ Out-of-Fold Class Co-Occurrence Second-Look Reranking!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("accuracy", 0.0) < 55.0:
            hints.append("Raw pixels underfit 32x32 natural objects: extract ZCA-whitened 6x6 patches + quadrant spatial pooling + HOG.")
        if diag.get("worst_class_acc", 0.0) < 35.0:
            hints.append(f"Ambiguous animal classes ({diag.get('worst_class', 'cat/dog')}): add polynomial Kernel Ridge & LOO class co-occurrence reranking.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        pk = _pack()
        X_tr = pk["c10_tr_x"].astype(np.float32) / np.float32(255.0)
        y_tr = pk["c10_tr_y"].astype(np.int64)
        X_ev = pk[f"c10_{split}_x"].astype(np.float32) / np.float32(255.0)
        y_ev = pk[f"c10_{split}_y"].astype(np.int64)

        clf = cls()
        try:
            clf.fit(X_tr.copy(), y_tr.copy())
            t0 = time.perf_counter()
            pr = np.asarray(clf.predict(X_ev.copy()), dtype=np.int64).reshape(-1)
            dt = time.perf_counter() - t0
        except Exception as exc:
            return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
        if pr.shape != y_ev.shape:
            return TaskEvalResult(self.name, split, error=f"Shape mismatch: {pr.shape} vs {y_ev.shape}")

        corr = (pr == y_ev).astype(np.float64)
        cls_accs = {CIFAR10_CLASSES[c]: round(float(corr[y_ev == c].mean() * 100.0), 1) for c in range(10)}
        worst_k = min(cls_accs, key=cls_accs.get)
        per_seed = [float(np.mean(chunk) * 100.0) for chunk in np.array_split(corr, 5)]
        return TaskEvalResult(
            self.name, split, float(corr.mean() * 100.0), per_seed, (dt / len(y_ev)) * 1000.0,
            {"accuracy": round(float(corr.mean() * 100.0), 2), "worst_class": worst_k, "worst_class_acc": cls_accs[worst_k], "per_class": cls_accs},
        )


@register_task
class FashionMnistRealTask(BaseTask):
    name = "fmnist_real"
    track = "vision"
    domain = "Real Fashion-MNIST Apparel vs 422K-Param ConvNet"
    policy_class = "Classifier"
    target_latency_ms = 2.0
    interface_hint = (
        "Define `class Classifier` with `fit(self, X_train, y_train)` and `predict(self, X) -> np.ndarray`. "
        "`X_train` is (3000, 28, 28) float32 in [0, 1] (real Fashion-MNIST apparel), `y_train` in 0..9. "
        "OOD introduces directional 2D illumination gradients + contrast shift + sensor speckle."
    )
    kit = (
        "HeuristicKit [Real Fashion-MNIST Zero-NN — Jiayi 75.py Pinverse Patches + Illumination Plane Removal]:\n"
        "1. Apply 3x3 median despiking, then fit & subtract a 2D linear illumination plane `(a + b*x + c*y)` from the "
        "outer 2-pixel border frame so directional OOD lighting vanishes completely!\n"
        "2. Convolve with regularized Moore-Penrose pseudoinverse (`pinverse`) 4x4 training patches across intensity "
        "and oriented gradient `(gx, gy)` views + cubed thresholded ReLU + power-norm `** 0.3`.\n"
        "3. Solve Leave-One-Out Polynomial Kernel Ridge + Stage-2 Co-Occurrence Meta-Kernel!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("accuracy", 0.0) < 82.0:
            return ["Boost silhouette & seam detail: remove border illumination plane, extract 4x4 pinverse patch responses + Sobel gradients, and solve polynomial Kernel Ridge."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        pk = _pack()
        X_tr = pk["fm_tr_x"].astype(np.float32) / np.float32(255.0)
        y_tr = pk["fm_tr_y"].astype(np.int64)
        X_ev = pk[f"fm_{split}_x"].astype(np.float32) / np.float32(255.0)
        y_ev = pk[f"fm_{split}_y"].astype(np.int64)

        clf = cls()
        try:
            clf.fit(X_tr.copy(), y_tr.copy())
            t0 = time.perf_counter()
            pr = np.asarray(clf.predict(X_ev.copy()), dtype=np.int64).reshape(-1)
            dt = time.perf_counter() - t0
        except Exception as exc:
            return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
        if pr.shape != y_ev.shape:
            return TaskEvalResult(self.name, split, error=f"Shape mismatch: {pr.shape} vs {y_ev.shape}")

        corr = (pr == y_ev).astype(np.float64)
        cls_accs = {FMNIST_CLASSES[c]: round(float(corr[y_ev == c].mean() * 100.0), 1) for c in range(10)}
        worst_k = min(cls_accs, key=cls_accs.get)
        per_seed = [float(np.mean(chunk) * 100.0) for chunk in np.array_split(corr, 5)]
        return TaskEvalResult(
            self.name, split, float(corr.mean() * 100.0), per_seed, (dt / len(y_ev)) * 1000.0,
            {"accuracy": round(float(corr.mean() * 100.0), 2), "worst_class": worst_k, "worst_class_acc": cls_accs[worst_k]},
        )


@register_task
class OmniglotRealTask(BaseTask):
    name = "omniglot_real"
    track = "vision"
    domain = "Real Omniglot 20-Way 1-Shot World Scripts vs 112K-Param ProtoConvNet"
    policy_class = "OneShotClassifier"
    target_latency_ms = 2.2
    interface_hint = (
        "Define `class OneShotClassifier` with `predict_episode(self, support: np.ndarray, queries: np.ndarray) -> np.ndarray`. "
        "`support` is (20, 28, 28) float32 in [0, 1] (1 real handwritten glyph per class 0..19 across 659 world-alphabet scripts); "
        "`queries` is (40, 28, 28). Return (40,) int64 labels! OOD adds writer affine slant/rotation/scale/stroke shift."
    )
    kit = (
        "HeuristicKit [Real Omniglot 20-Way 1-Shot — Moment-Deskewed Chamfer + Tangent Field]:\n"
        "1. Canonicalize ink center-of-mass `(cx, cy)` and 2D inertia covariance (`vxx, vyy, vxy` shear deskewing) "
        "so writer slant, translation, and scale variations align onto a canonical frame.\n"
        "2. Compute bidirectional Euclidean Distance-Transform Chamfer distance + 4-orientation unsigned stroke-tangent "
        "field similarity across small rotation candidates `(-0.30..+0.30 rad)`!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("episode_mean_acc", 0.0) < 78.0:
            return ["Raw pixel L2 breaks across different human writers! Deskew 2D ink covariance moments and combine Euclidean distance-transform Chamfer + stroke-tangent HOG across small rotations."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        pk = _pack()
        sups = pk[f"om_{split}_sup"].astype(np.float32) / np.float32(255.0)
        qrys = pk[f"om_{split}_qry"].astype(np.float32) / np.float32(255.0)
        lbls = pk[f"om_{split}_lbl"].astype(np.int64)

        clf = cls()
        ep_accs = []
        elapsed, n_q = 0.0, 0
        for ep in range(len(sups)):
            t0 = time.perf_counter()
            try:
                pr = np.asarray(clf.predict_episode(sups[ep].copy(), qrys[ep].copy()), dtype=np.int64).reshape(-1)
            except Exception as exc:
                return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
            elapsed += time.perf_counter() - t0
            if pr.shape != lbls[ep].shape:
                return TaskEvalResult(self.name, split, error=f"Shape mismatch: {pr.shape} vs {lbls[ep].shape}")
            n_q += len(pr)
            ep_accs.append(float((pr == lbls[ep]).mean() * 100.0))

        return TaskEvalResult(
            self.name, split, float(np.mean(ep_accs)), ep_accs, (elapsed / max(n_q, 1)) * 1000.0,
            {"episode_mean_acc": round(float(np.mean(ep_accs)), 2), "worst_3_episodes": [round(x, 2) for x in sorted(ep_accs)[:3]]},
        )
