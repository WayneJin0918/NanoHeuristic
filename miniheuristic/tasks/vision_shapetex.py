"""Task 2: Vision-ShapeTex — Non-neural 12-class compositional RGB image classification.

Inspired by ImageNet-1K Heuristic Learning (Fisher vectors + ridge + calibration):
- Images: 24x24x3 float32 in [0, 1].
- 12 classes formed by 4 shapes (circle, square, triangle, ring/cross) x 3 textures
  (horizontal stripes, diagonal stripes, checkerboard/dots) with class-correlated
  but noisy color palettes, random translation, scale, rotation, and background clutter.
- ID split: 720 train, 360 dev images (evaluated across 3 deterministic folds/subsets).
- OOD split: 480 held-out images with unseen rotation range, illumination/contrast shift,
  color-bias inversion on 35% of samples, and higher background clutter.
- Tests whether the heuristic discovers real shift/rotation-tolerant visual features
  (gradients/HOG, frequency/texture filters, color stats, closed-form ridge/LDA) rather
  than fragile raw-pixel templates or shortcut color memorization.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from miniheuristic.tasks.base import BaseTask, TaskEvalResult

NUM_CLASSES = 12
IMG_SIZE = 24

# 4 shapes x 3 textures = 12 classes
_BASE_COLORS = np.array(
    [
        [0.82, 0.28, 0.24],
        [0.24, 0.72, 0.34],
        [0.25, 0.45, 0.85],
        [0.85, 0.68, 0.20],
        [0.72, 0.30, 0.78],
        [0.20, 0.75, 0.75],
    ],
    dtype=np.float32,
)


def _render_sample(rng: np.random.Generator, label: int, ood: bool) -> np.ndarray:
    shape_id = label // 3  # 0: circle, 1: diamond/square, 2: triangle, 3: cross/plus
    tex_id = label % 3  # 0: horizontal stripes, 1: diagonal stripes, 2: radial/dots

    # Background with gentle gradient + clutter
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    bg_base = rng.uniform(0.10, 0.35, size=3).astype(np.float32)
    grad_dir = rng.uniform(0, 2 * math.pi)
    grad_amp = rng.uniform(0.05, 0.14 if not ood else 0.22)
    grad = ((xx - 12.0) * math.cos(grad_dir) + (yy - 12.0) * math.sin(grad_dir)) / 24.0
    img = bg_base[None, None, :] + grad[:, :, None] * grad_amp

    # Random clutter blobs
    n_clutter = int(rng.integers(1, 3 if not ood else 5))
    for _ in range(n_clutter):
        cx = rng.uniform(0, IMG_SIZE)
        cy = rng.uniform(0, IMG_SIZE)
        r = rng.uniform(2.0, 4.5)
        m = ((xx - cx) ** 2 + (yy - cy) ** 2) < (r * r)
        c_col = rng.uniform(0.15, 0.55, size=3).astype(np.float32)
        img[m] = 0.65 * img[m] + 0.35 * c_col

    # Foreground geometry
    cx = 12.0 + rng.uniform(-3.0, 3.0)
    cy = 12.0 + rng.uniform(-3.0, 3.0)
    scale = rng.uniform(5.8, 7.6) if not ood else rng.uniform(5.2, 8.0)
    angle = rng.uniform(-0.35, 0.35) if not ood else rng.uniform(-0.95, 0.95)

    dx = xx - cx
    dy = yy - cy
    ca, sa = math.cos(angle), math.sin(angle)
    rx = dx * ca + dy * sa
    ry = -dx * sa + dy * ca

    if shape_id == 0:  # Circle
        mask = (rx * rx + ry * ry) <= (scale * scale)
    elif shape_id == 1:  # Square
        mask = (np.abs(rx) <= scale * 0.85) & (np.abs(ry) <= scale * 0.85)
    elif shape_id == 2:  # Triangle
        # Equilateral-ish triangle centered at (0, 0)
        h = scale * 1.15
        mask = (ry >= -h * 0.55) & (ry <= h * 0.65) & (np.abs(rx) <= (h * 0.65 - ry) * 0.72)
    else:  # Cross / Plus
        arm = scale * 0.34
        mask = ((np.abs(rx) <= arm) & (np.abs(ry) <= scale * 0.98)) | (
            (np.abs(ry) <= arm) & (np.abs(rx) <= scale * 0.98)
        )

    # Texture pattern inside object (in object-local coords so it rotates with shape!)
    if tex_id == 0:  # Horizontal stripes
        tex = 0.5 + 0.5 * np.sin(ry * 1.45)
    elif tex_id == 1:  # Diagonal high-freq stripes
        tex = 0.5 + 0.5 * np.sin((rx + ry) * 1.25)
    else:  # Checker / dot grid
        tex = 0.5 + 0.5 * (np.sin(rx * 1.35) * np.sin(ry * 1.35))

    # Color with shortcut correlation on ID, partially broken on OOD!
    if (not ood and rng.random() < 0.75) or (ood and rng.random() < 0.40):
        fg_color = _BASE_COLORS[label % len(_BASE_COLORS)].copy()
    else:
        fg_color = _BASE_COLORS[int(rng.integers(0, len(_BASE_COLORS)))].copy()
    fg_color = np.clip(fg_color + rng.normal(0.0, 0.08, size=3), 0.15, 0.98).astype(np.float32)

    fg_img = fg_color[None, None, :] * (0.45 + 0.55 * tex[:, :, None])
    img = np.where(mask[:, :, None], fg_img, img)

    # Global illumination/contrast jitter & sensor noise
    if ood:
        contrast = float(rng.uniform(0.70, 1.35))
        bright = float(rng.uniform(-0.12, 0.12))
        img = (img - 0.5) * contrast + 0.5 + bright
        noise_std = 0.055
    else:
        noise_std = 0.032

    img += rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _generate_dataset(seed: int, n_per_class: int, ood: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for c in range(NUM_CLASSES):
        for _ in range(n_per_class):
            xs.append(_render_sample(rng, c, ood=ood))
            ys.append(c)
    X = np.stack(xs, axis=0)
    y = np.array(ys, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


# Deterministic cached splits so evaluation is blazing fast (<0.5s)
_DATA_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def get_vision_splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if not _DATA_CACHE:
        _DATA_CACHE["train"] = _generate_dataset(seed=202601, n_per_class=60, ood=False)  # 720
        _DATA_CACHE["id"] = _generate_dataset(seed=202602, n_per_class=30, ood=False)  # 360
        _DATA_CACHE["ood"] = _generate_dataset(seed=202699, n_per_class=40, ood=True)  # 480
    return _DATA_CACHE


class VisionShapeTexTask(BaseTask):
    name = "vision_shapetex"
    domain = "Non-Neural Vision"
    target_latency_ms = 0.8
    interface_hint = (
        "Define `class Classifier` with `fit(self, X_train: np.ndarray, y_train: np.ndarray)` and "
        "`predict(self, X: np.ndarray) -> np.ndarray`. X has shape (N, 24, 24, 3) float32 in [0,1], "
        "y has integer labels 0..11 (4 shapes x 3 textures, with color shortcuts that shift on OOD). "
        "No neural nets or gradient descent! Optional module-level `PARAMS = {...}` dict."
    )

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        clf_cls = getattr(module, "Classifier", None)
        if clf_cls is None:
            return TaskEvalResult(self.name, split, 0.0, [], 0.0, error="Missing class `Classifier`")

        splits = get_vision_splits()
        X_train, y_train = splits["train"]
        X_eval, y_eval = splits[split]

        clf = clf_cls()
        t_fit0 = time.perf_counter()
        try:
            clf.fit(X_train.copy(), y_train.copy())
        except Exception as exc:
            return TaskEvalResult(self.name, split, 0.0, [], 0.0, error=f"fit() error: {exc}")
        fit_sec = time.perf_counter() - t_fit0

        t_pred0 = time.perf_counter()
        try:
            preds = np.asarray(clf.predict(X_eval.copy()), dtype=np.int64).reshape(-1)
        except Exception as exc:
            return TaskEvalResult(self.name, split, 0.0, [], 0.0, error=f"predict() error: {exc}")
        pred_sec = time.perf_counter() - t_pred0

        if preds.shape[0] != y_eval.shape[0]:
            return TaskEvalResult(
                self.name,
                split,
                0.0,
                [],
                0.0,
                error=f"Shape mismatch: got {preds.shape}, expected {y_eval.shape}",
            )

        # Compute overall accuracy + 4 stratified slice scores for variance tracking
        correct = (preds == y_eval).astype(np.float64)
        overall_acc = float(np.mean(correct) * 100.0)
        chunks = np.array_split(correct, 4)
        per_seed = [float(np.mean(c) * 100.0) for c in chunks]

        # Detailed confusion diagnostics
        per_class_acc = {}
        shape_correct = float(np.mean((preds // 3) == (y_eval // 3)) * 100.0)
        tex_correct = float(np.mean((preds % 3) == (y_eval % 3)) * 100.0)
        confusion_pairs: dict[str, int] = {}
        for c in range(NUM_CLASSES):
            m = y_eval == c
            per_class_acc[f"c{c}"] = round(float(np.mean(preds[m] == c) * 100.0), 1)
        for yt, yp in zip(y_eval, preds):
            if yt != yp:
                key = f"{int(yt)}->{int(yp)}"
                confusion_pairs[key] = confusion_pairs.get(key, 0) + 1
        top_confusions = sorted(confusion_pairs.items(), key=lambda kv: -kv[1])[:5]

        latency_ms = (pred_sec / max(len(y_eval), 1)) * 1000.0
        diagnostics = {
            "fit_time_sec": round(fit_sec, 3),
            "shape_acc": round(shape_correct, 2),
            "texture_acc": round(tex_correct, 2),
            "top_confusions": top_confusions,
            "worst_3_classes": sorted(per_class_acc.items(), key=lambda kv: kv[1])[:3],
        }
        return TaskEvalResult(self.name, split, overall_acc, per_seed, latency_ms, diagnostics)
