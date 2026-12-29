"""Task 2: Vision-ShapeTex — Non-neural 12-class compositional RGB image classification."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from miniheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

NUM_CLASSES = 12
IMG_SIZE = 24
_YY, _XX = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
_BASE_COLORS = np.array([
    [0.82, 0.28, 0.24], [0.24, 0.72, 0.34], [0.25, 0.45, 0.85],
    [0.85, 0.68, 0.20], [0.72, 0.30, 0.78], [0.20, 0.75, 0.75],
], dtype=np.float32)
_DATA_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _render_sample(rng: np.random.Generator, label: int, ood: bool) -> np.ndarray:
    shape_id, tex_id = label // 3, label % 3
    bg_base = rng.uniform(0.10, 0.35, size=3).astype(np.float32)
    grad_dir = rng.uniform(0, 2 * math.pi)
    grad_amp = rng.uniform(0.05, 0.14 if not ood else 0.22)
    grad = ((_XX - 12.0) * math.cos(grad_dir) + (_YY - 12.0) * math.sin(grad_dir)) / 24.0
    img = bg_base[None, None, :] + grad[:, :, None] * grad_amp

    for _ in range(int(rng.integers(1, 3 if not ood else 5))):
        cx, cy, r = rng.uniform(0, IMG_SIZE), rng.uniform(0, IMG_SIZE), rng.uniform(2.0, 4.5)
        m = ((_XX - cx) ** 2 + (_YY - cy) ** 2) < (r * r)
        img[m] = 0.65 * img[m] + 0.35 * rng.uniform(0.15, 0.55, size=3).astype(np.float32)

    cx, cy = 12.0 + rng.uniform(-3.0, 3.0), 12.0 + rng.uniform(-3.0, 3.0)
    scale = rng.uniform(5.8, 7.6) if not ood else rng.uniform(5.2, 8.0)
    ang = rng.uniform(-0.35, 0.35) if not ood else rng.uniform(-0.95, 0.95)
    dx, dy = _XX - cx, _YY - cy
    ca, sa = math.cos(ang), math.sin(ang)
    rx, ry = dx * ca + dy * sa, -dx * sa + dy * ca

    if shape_id == 0:
        mask = (rx * rx + ry * ry) <= (scale * scale)
    elif shape_id == 1:
        mask = (np.abs(rx) <= scale * 0.85) & (np.abs(ry) <= scale * 0.85)
    elif shape_id == 2:
        h = scale * 1.15
        mask = (ry >= -h * 0.55) & (ry <= h * 0.65) & (np.abs(rx) <= (h * 0.65 - ry) * 0.72)
    else:
        arm = scale * 0.34
        mask = ((np.abs(rx) <= arm) & (np.abs(ry) <= scale * 0.98)) | (
            (np.abs(ry) <= arm) & (np.abs(rx) <= scale * 0.98)
        )

    if tex_id == 0:
        tex = 0.5 + 0.5 * np.sin(ry * 1.45)
    elif tex_id == 1:
        tex = 0.5 + 0.5 * np.sin((rx + ry) * 1.25)
    else:
        tex = 0.5 + 0.5 * (np.sin(rx * 1.35) * np.sin(ry * 1.35))

    if (not ood and rng.random() < 0.75) or (ood and rng.random() < 0.40):
        fg_color = _BASE_COLORS[label % len(_BASE_COLORS)].copy()
    else:
        fg_color = _BASE_COLORS[int(rng.integers(0, len(_BASE_COLORS)))].copy()
    fg_color = np.clip(fg_color + rng.normal(0.0, 0.08, size=3), 0.15, 0.98).astype(np.float32)

    img = np.where(mask[:, :, None], fg_color[None, None, :] * (0.45 + 0.55 * tex[:, :, None]), img)
    if ood:
        contrast, bright = float(rng.uniform(0.70, 1.35)), float(rng.uniform(-0.12, 0.12))
        img = (img - 0.5) * contrast + 0.5 + bright
    noise_std = 0.055 if ood else 0.032
    img += rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _generate_dataset(seed: int, n_per_class: int, ood: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs = [_render_sample(rng, c, ood) for c in range(NUM_CLASSES) for _ in range(n_per_class)]
    ys = np.repeat(np.arange(NUM_CLASSES, dtype=np.int64), n_per_class)
    perm = rng.permutation(len(ys))
    return np.stack(xs, axis=0)[perm], ys[perm]


def get_vision_splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if not _DATA_CACHE:
        _DATA_CACHE["train"] = _generate_dataset(202601, 60, ood=False)
        _DATA_CACHE["id"] = _generate_dataset(202602, 30, ood=False)
        _DATA_CACHE["ood"] = _generate_dataset(202699, 40, ood=True)
    return _DATA_CACHE


@register_task
class VisionShapeTexTask(BaseTask):
    name = "vision_shapetex"
    domain = "Non-Neural Vision"
    policy_class = "Classifier"
    target_latency_ms = 0.8
    interface_hint = (
        "Define `class Classifier` with `fit(self, X_train, y_train)` and `predict(self, X) -> np.ndarray`. "
        "X is (N, 24, 24, 3) float32 in [0,1], y in 0..11 (4 shapes x 3 textures; color shortcuts shift on OOD)."
    )
    kit = (
        "HeuristicKit [Non-Neural Vision]:\n"
        "1. Segment foreground via border-median RGB distance (eliminates color shortcuts!).\n"
        "2. Extract shift/rotation-invariant shape moments + interior structure-tensor/Hessian/FFT texture.\n"
        "3. Or compose `extract_invariant_shape_texture` & `closed_form_rbf_ridge_*` from `miniheuristic.primitives`."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = ["Avoid raw RGB color averages (color shortcuts invert on OOD); use closed-form Kernel/Ridge."]
        if diag.get("shape_acc", 0) < 80:
            hints.append("Low shape accuracy: segment foreground and use radial/angular moments.")
        if diag.get("texture_acc", 0) < 80:
            hints.append("Low texture accuracy: extract interior Hessian/structure-tensor/2D-FFT features.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        clf_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        splits = get_vision_splits()
        X_tr, y_tr = splits["train"]
        X_ev, y_ev = splits[split]
        clf = clf_cls()

        t0 = time.perf_counter()
        try:
            clf.fit(X_tr.copy(), y_tr.copy())
        except Exception as exc:
            return TaskEvalResult(self.name, split, error=f"fit() error: {exc}")
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        try:
            preds = np.asarray(clf.predict(X_ev.copy()), dtype=np.int64).reshape(-1)
        except Exception as exc:
            return TaskEvalResult(self.name, split, error=f"predict() error: {exc}")
        pred_sec = time.perf_counter() - t1

        if preds.shape != y_ev.shape:
            return TaskEvalResult(self.name, split, error=f"Shape mismatch: {preds.shape} vs {y_ev.shape}")

        correct = (preds == y_ev).astype(np.float64)
        per_seed = [float(np.mean(c) * 100.0) for c in np.array_split(correct, 4)]
        per_cls = {f"c{c}": round(float(np.mean(preds[y_ev == c] == c) * 100.0), 1) for c in range(NUM_CLASSES)}
        wrong = preds != y_ev
        pairs, counts = np.unique(np.stack([y_ev[wrong], preds[wrong]], axis=1), axis=0, return_counts=True)
        order = np.argsort(-counts)[:5]
        top_conf = [(f"{int(pairs[i, 0])}->{int(pairs[i, 1])}", int(counts[i])) for i in order]

        return TaskEvalResult(
            self.name,
            split,
            float(np.mean(correct) * 100.0),
            per_seed,
            (pred_sec / max(len(y_ev), 1)) * 1000.0,
            {
                "fit_time_sec": round(fit_sec, 3),
                "shape_acc": round(float(np.mean((preds // 3) == (y_ev // 3)) * 100.0), 2),
                "texture_acc": round(float(np.mean((preds % 3) == (y_ev % 3)) * 100.0), 2),
                "top_confusions": top_conf,
                "worst_3_classes": sorted(per_cls.items(), key=lambda kv: kv[1])[:3],
            },
        )
