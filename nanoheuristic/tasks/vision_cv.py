"""Zero-NN Computer Vision Track (`track = "vision"`, 3 Tasks).

Directly inspired by Jiayi Weng (@trinkle23897), "Beating Neural Nets with Code"
(ImageNet/CIFAR-100 Fisher+Ridge+CrossCheck, Omniglot 20-way 1-shot, CamVid Dense Segmentation):
1. `vision_shapetex` — 12-class 24x24 RGB shape x texture classification (color shortcuts invert on OOD)
2. `vision_oneshot`  — 20-way 1-shot glyph recognition under affine shear/rotation/stroke-width OOD
3. `vision_seg`      — 5-class 24x24 dense scene semantic segmentation (`mIoU`) under twilight/shadow OOD
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import affine_transform, binary_dilation, binary_erosion, gaussian_filter

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

# ---------------------------------------------------------------------------
# 1. vision_shapetex (12-Class Compositional RGB Recognition)
# ---------------------------------------------------------------------------

NUM_CLASSES = 12
IMG_SIZE = 24
_YY, _XX = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
_BASE_COLORS = np.array([
    [0.82, 0.28, 0.24], [0.24, 0.72, 0.34], [0.25, 0.45, 0.85],
    [0.85, 0.68, 0.20], [0.72, 0.30, 0.78], [0.20, 0.75, 0.75],
], dtype=np.float32)
_ST_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _render_shapetex(rng: np.random.Generator, label: int, ood: bool) -> np.ndarray:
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
    img += rng.normal(0.0, 0.055 if ood else 0.032, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _gen_st_ds(seed: int, n_per_class: int, ood: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs = [_render_shapetex(rng, c, ood) for c in range(NUM_CLASSES) for _ in range(n_per_class)]
    ys = np.repeat(np.arange(NUM_CLASSES, dtype=np.int64), n_per_class)
    perm = rng.permutation(len(ys))
    return np.stack(xs, axis=0)[perm], ys[perm]


@register_task
class VisionShapeTexTask(BaseTask):
    name = "vision_shapetex"
    track = "vision"
    domain = "Zero-NN 12-Class Image Classification"
    policy_class = "Classifier"
    target_latency_ms = 0.8
    interface_hint = (
        "Define `class Classifier` with `fit(self, X_train, y_train)` and `predict(self, X) -> np.ndarray`. "
        "X is (N, 24, 24, 3) float32 in [0,1], y in 0..11 (4 shapes x 3 textures; color shortcuts shift on OOD)."
    )
    kit = (
        "HeuristicKit [Zero-NN Classification — Jiayi Weng Fisher/Invariant + Cross-Check]:\n"
        "1. Segment foreground via border-median RGB distance to strip away spurious color shortcuts.\n"
        "2. Extract shift/rotation-invariant radial/Fourier-harmonic shape moments + Hessian/FFT texture + closed-form Ridge.\n"
        "3. Double-check ambiguous top candidates using out-of-fold class score co-occurrence ('check rabbits for Persian cats')."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("shape_acc", 0) < 82:
            hints.append("Low shape accuracy: segment foreground and use radial/angular moments.")
        if diag.get("texture_acc", 0) < 82:
            hints.append("Low texture accuracy: extract interior Hessian/structure-tensor/2D-FFT features.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        clf_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        if not _ST_CACHE:
            _ST_CACHE["train"] = _gen_st_ds(202601, 60, ood=False)
            _ST_CACHE["id"] = _gen_st_ds(202602, 30, ood=False)
            _ST_CACHE["ood"] = _gen_st_ds(202699, 40, ood=True)
        X_tr, y_tr = _ST_CACHE["train"]
        X_ev, y_ev = _ST_CACHE[split]
        clf = clf_cls()
        try:
            clf.fit(X_tr.copy(), y_tr.copy())
            t1 = time.perf_counter()
            preds = np.asarray(clf.predict(X_ev.copy()), dtype=np.int64).reshape(-1)
            pred_sec = time.perf_counter() - t1
        except Exception as exc:
            return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
        if preds.shape != y_ev.shape:
            return TaskEvalResult(self.name, split, error=f"Shape mismatch: {preds.shape} vs {y_ev.shape}")
        correct = (preds == y_ev).astype(np.float64)
        per_seed = [float(np.mean(c) * 100.0) for c in np.array_split(correct, 4)]
        return TaskEvalResult(
            self.name, split, float(np.mean(correct) * 100.0), per_seed, (pred_sec / len(y_ev)) * 1000.0,
            {
                "shape_acc": round(float(np.mean((preds // 3) == (y_ev // 3)) * 100.0), 2),
                "texture_acc": round(float(np.mean((preds % 3) == (y_ev % 3)) * 100.0), 2),
            },
        )


# ---------------------------------------------------------------------------
# 2. vision_oneshot (Omniglot-Style 20-Way 1-Shot Handwritten Glyph Recognition)
# ---------------------------------------------------------------------------

# 20 distinct multi-stroke vector glyphs in [-1, 1]^2 (segments & arcs)
_GLYPH_STROKES: list[list[tuple[float, float, float, float]]] = [
    [(-0.6, 0.7, 0.0, -0.7), (0.6, 0.7, 0.0, -0.7), (-0.35, 0.1, 0.35, 0.1)],  # A
    [(-0.55, -0.7, -0.55, 0.7), (-0.55, -0.7, 0.45, -0.7), (-0.55, 0.0, 0.35, 0.0), (-0.55, 0.7, 0.5, 0.7)],  # E
    [(-0.55, -0.7, 0.55, -0.7), (0.0, -0.7, 0.0, 0.7)],  # T
    [(-0.55, -0.7, -0.55, 0.7), (0.55, -0.7, 0.55, 0.7), (-0.55, 0.0, 0.55, 0.0)],  # H
    [(-0.55, -0.7, -0.55, 0.7), (-0.55, 0.7, 0.55, 0.7)],  # L
    [(-0.55, -0.7, 0.55, 0.7), (0.55, -0.7, -0.55, 0.7)],  # X
    [(-0.55, -0.7, 0.55, -0.7), (0.55, -0.7, -0.55, 0.7), (-0.55, 0.7, 0.55, 0.7)],  # Z
    [(-0.55, 0.7, -0.55, -0.7), (-0.55, -0.7, 0.55, 0.7), (0.55, 0.7, 0.55, -0.7)],  # N
    [(-0.6, -0.7, 0.0, 0.7), (0.6, -0.7, 0.0, 0.7)],  # V
    [(-0.6, -0.6, 0.0, 0.1), (0.6, -0.6, 0.0, 0.1), (0.0, 0.1, 0.0, 0.75)],  # Y
    [(-0.55, -0.55, 0.55, -0.55), (0.55, -0.55, 0.55, 0.55), (0.55, 0.55, -0.55, 0.55), (-0.55, 0.55, -0.55, -0.55)],  # Box
    [(0.0, -0.75, 0.7, 0.0), (0.7, 0.0, 0.0, 0.75), (0.0, 0.75, -0.7, 0.0), (-0.7, 0.0, 0.0, -0.75)],  # Diamond
    [(0.0, -0.75, 0.0, 0.75), (-0.7, 0.0, 0.7, 0.0), (-0.45, -0.5, 0.45, -0.5)],  # Torii/Cross
    [(-0.55, -0.65, 0.55, -0.65), (-0.55, 0.65, 0.55, 0.65), (0.0, -0.65, 0.0, 0.65)],  # I-beam
    [(-0.55, -0.7, -0.55, 0.7), (-0.55, -0.7, 0.5, -0.25), (0.5, -0.25, -0.55, 0.15)],  # P
    [(-0.55, -0.7, -0.55, 0.7), (0.45, -0.65, -0.5, 0.0), (-0.5, 0.0, 0.5, 0.7)],  # K
    [(-0.6, 0.7, -0.6, -0.65), (-0.6, -0.65, 0.0, 0.2), (0.0, 0.2, 0.6, -0.65), (0.6, -0.65, 0.6, 0.7)],  # M
    [(-0.5, -0.65, 0.5, -0.65), (0.5, -0.65, 0.5, 0.0), (0.5, 0.0, -0.5, 0.0), (-0.5, 0.0, -0.5, 0.65), (-0.5, 0.65, 0.55, 0.65)],  # S-step
    [(-0.6, -0.35, 0.0, -0.75), (0.0, -0.75, 0.6, -0.35), (-0.4, -0.35, -0.4, 0.7), (0.4, -0.35, 0.4, 0.7)],  # Arch
    [(-0.6, -0.6, 0.6, -0.6), (0.0, -0.6, -0.5, 0.65), (-0.5, 0.65, 0.55, 0.65), (0.35, 0.25, 0.65, 0.75)],  # Mu/Radical
]
_GY, _GX = np.mgrid[0:28, 0:28].astype(np.float32)
_ONESHOT_CACHE: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}


def _raster_glyph(cid: int) -> np.ndarray:
    px, py = (_GX - 13.5) / 9.8, (_GY - 13.5) / 9.8
    canvas = np.zeros((28, 28), dtype=np.float32)
    for x1, y1, x2, y2 in _GLYPH_STROKES[cid]:
        vx, vy = x2 - x1, y2 - y1
        ln2 = vx * vx + vy * vy + 1e-6
        t = np.clip(((px - x1) * vx + (py - y1) * vy) / ln2, 0.0, 1.0)
        d2 = (px - (x1 + t * vx)) ** 2 + (py - (y1 + t * vy)) ** 2
        canvas = np.maximum(canvas, np.exp(-d2 / (2.0 * 0.085**2)))
    return (canvas > 0.35).astype(np.float32)


_BASE_GLYPHS = np.stack([_raster_glyph(i) for i in range(20)], axis=0)


def _perturb_glyph(base: np.ndarray, rng: np.random.Generator, ood: bool, clean: bool = False) -> np.ndarray:
    if clean:
        ang = float(rng.uniform(-0.05, 0.05))
        sc, shx, tx, ty = 1.0, 0.0, float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6))
    elif not ood:
        ang = float(rng.uniform(-0.18, 0.18))
        sc = float(rng.uniform(0.90, 1.10))
        shx = float(rng.uniform(-0.08, 0.08))
        tx, ty = float(rng.uniform(-2.2, 2.2)), float(rng.uniform(-2.2, 2.2))
    else:
        ang = float(rng.uniform(-0.44, 0.44))
        sc = float(rng.uniform(0.76, 1.24))
        shx = float(rng.uniform(-0.24, 0.24))
        tx, ty = float(rng.uniform(-3.6, 3.6)), float(rng.uniform(-3.6, 3.6))

    ca, sa = math.cos(ang), math.sin(ang)
    mat = np.array([[ca, -sa], [sa, ca]], dtype=np.float64) @ np.array([[1.0 / sc, shx], [0.0, 1.0 / sc]], dtype=np.float64)
    c = np.array([13.5, 13.5])
    off = c - mat @ (c + np.array([ty, tx]))
    warped = affine_transform(base, mat, offset=off, order=1, mode="constant", cval=0.0)
    bw = warped > 0.35
    if ood:
        op = int(rng.choice([-1, 0, 1, 1]))
        if op == 1:
            bw = binary_dilation(bw, iterations=1)
        elif op == -1 and bw.sum() > 28:
            bw = binary_erosion(bw, iterations=1)
    out = gaussian_filter(bw.astype(np.float32), sigma=0.55 if not ood else float(rng.uniform(0.4, 0.85)))
    if out.max() > 1e-4:
        out /= out.max()
    noise = rng.normal(0.0, 0.03 if not ood else 0.075, size=out.shape).astype(np.float32)
    return np.clip(out + noise, 0.0, 1.0)


@register_task
class VisionOneShotTask(BaseTask):
    name = "vision_oneshot"
    track = "vision"
    domain = "Omniglot-Style 20-Way 1-Shot Recognition"
    policy_class = "OneShotClassifier"
    target_latency_ms = 1.5
    interface_hint = (
        "Define `class OneShotClassifier` with `predict_episode(self, support: np.ndarray, queries: np.ndarray) -> np.ndarray`. "
        "`support` is (20, 28, 28) [1 reference glyph per class 0..19]; `queries` is (80, 28, 28). Return (80,) int64 labels!"
    )
    kit = (
        "HeuristicKit [20-Way 1-Shot Glyph Recognition — Zero-NN]:\n"
        "1. Binarize & normalize spatial moments (translate center-of-mass to center & scale by RMS radius / bounding box).\n"
        "2. Combine Chamfer / Euclidean distance-transform matching + oriented gradient (HOG) zones + small rotation search!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("accuracy", 0.0) < 75.0:
            return ["Raw pixel L2 fails under translation/rotation/shear! Center glyphs by CoM + RMS radius and match HOG + distance transform."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        if split not in _ONESHOT_CACHE:
            ood = split == "ood"
            rng = np.random.default_rng(8800 if ood else 8100)
            eps = []
            for _ in range(8 if not ood else 10):
                sup = np.stack([_perturb_glyph(_BASE_GLYPHS[c], rng, False, clean=True) for c in range(20)], axis=0)
                qs, ys = [], []
                for c in range(20):
                    for _ in range(4):
                        qs.append(_perturb_glyph(_BASE_GLYPHS[c], rng, ood=ood))
                        ys.append(c)
                p = rng.permutation(len(ys))
                eps.append((sup, np.stack(qs, axis=0)[p], np.array(ys, dtype=np.int64)[p]))
            _ONESHOT_CACHE[split] = eps

        model = cls()
        per_ep, total_q, elapsed = [], 0, 0.0
        for sup, qs, ys in _ONESHOT_CACHE[split]:
            t0 = time.perf_counter()
            try:
                pr = np.asarray(model.predict_episode(sup.copy(), qs.copy()), dtype=np.int64).reshape(-1)
            except Exception as exc:
                return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
            elapsed += time.perf_counter() - t0
            total_q += len(ys)
            if pr.shape != ys.shape:
                return TaskEvalResult(self.name, split, error=f"Expected {ys.shape}, got {pr.shape}")
            per_ep.append(float(np.mean(pr == ys) * 100.0))

        return TaskEvalResult(
            self.name, split, float(np.mean(per_ep)), per_ep, (elapsed / max(total_q, 1)) * 1000.0,
            {"accuracy": round(float(np.mean(per_ep)), 2), "worst_episode": round(min(per_ep), 2)},
        )


# ---------------------------------------------------------------------------
# 3. vision_seg (CamVid-Style Dense 5-Class Scene Semantic Segmentation mIoU)
# ---------------------------------------------------------------------------

_SEG_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_SY, _SX = np.mgrid[0:24, 0:24].astype(np.float32)


def _render_street_scene(rng: np.random.Generator, ood: bool) -> tuple[np.ndarray, np.ndarray]:
    """5 classes: 0=Sky, 1=Building(brick grid), 2=Road(perspective), 3=Foliage(organic), 4=Vehicle(foreground box)."""
    horizon = float(rng.uniform(8.5, 12.5))
    lbl = np.zeros((24, 24), dtype=np.int64)
    img = np.zeros((24, 24, 3), dtype=np.float32)

    # 0: Sky gradient
    sky_t = np.clip(_SY / max(horizon, 1.0), 0.0, 1.0)
    img[:, :] = np.array([0.42, 0.66, 0.94])[None, None, :] * (1.0 - 0.25 * sky_t[:, :, None])

    # 2: Road below horizon
    road_m = _SY >= horizon
    lbl[road_m] = 2
    lanes = ((np.abs(_SX - 12.0 - 0.35 * (_SY - horizon) * float(rng.uniform(-0.8, 0.8))) < 0.8) & ((_SY.astype(int) % 4) < 2)).astype(np.float32)
    road_rgb = np.array([0.28, 0.30, 0.33])[None, None, :] + 0.38 * lanes[:, :, None]
    img = np.where(road_m[:, :, None], road_rgb, img)

    # 1: Left/Right Buildings with brick/window grid texture
    bw_l = float(rng.uniform(4.5, 8.5))
    bh_l = float(rng.uniform(2.0, 6.0))
    bld_m = ((_SX < bw_l) & (_SY >= bh_l) & (_SY < horizon + 3.0))
    if rng.random() < 0.85:
        bw_r = float(rng.uniform(15.5, 19.5))
        bh_r = float(rng.uniform(2.0, 6.5))
        bld_m |= ((_SX >= bw_r) & (_SY >= bh_r) & (_SY < horizon + 3.0))
    win = (((_SX.astype(int) % 3) == 1) & ((_SY.astype(int) % 3) == 1)).astype(np.float32)
    bld_rgb = np.array([0.64, 0.44, 0.34])[None, None, :] * (0.75 + 0.45 * win[:, :, None])
    lbl[bld_m] = 1
    img = np.where(bld_m[:, :, None], bld_rgb, img)

    # 3: Foliage/Tree blob with high-frequency dappled texture
    tx = float(rng.uniform(5.0, 19.0))
    ty = float(rng.uniform(5.5, 11.5))
    tr = float(rng.uniform(3.4, 5.0))
    dapple = rng.uniform(-0.18, 0.18, size=(24, 24)).astype(np.float32)
    tree_m = (((_SX - tx) ** 2 + (_SY - ty) ** 2) <= (tr + 0.6 * np.sin(_SX * 1.9)) ** 2)
    tree_rgb = np.clip(np.array([0.20, 0.56, 0.24])[None, None, :] + dapple[:, :, None], 0.05, 0.95)
    lbl[tree_m] = 3
    img = np.where(tree_m[:, :, None], tree_rgb, img)

    # 4: Foreground Vehicle on road
    vx = float(rng.uniform(6.5, 17.5))
    vy = float(rng.uniform(horizon + 3.0, 20.5))
    vw, vh = float(rng.uniform(2.3, 3.3)), float(rng.uniform(1.6, 2.4))
    veh_m = (np.abs(_SX - vx) <= vw) & (np.abs(_SY - vy) <= vh)
    stripe = (np.abs(_SY - vy) < 0.65).astype(np.float32)
    veh_col = np.array([0.86, 0.22, 0.20]) if rng.random() < 0.5 else np.array([0.88, 0.74, 0.16])
    veh_rgb = veh_col[None, None, :] * (0.72 + 0.35 * stripe[:, :, None])
    lbl[veh_m] = 4
    img = np.where(veh_m[:, :, None], veh_rgb, img)

    if ood:
        # Twilight / sodium-lamp white-balance cast + diagonal cast shadow + haze
        wb = rng.uniform([0.72, 0.78, 0.72], [1.32, 1.15, 1.32]).astype(np.float32)
        img *= wb[None, None, :]
        sh_ang = float(rng.uniform(0, 2 * math.pi))
        shadow = ((_SX - 12.0) * math.cos(sh_ang) + (_SY - 12.0) * math.sin(sh_ang)) > float(rng.uniform(-3.0, 3.0))
        img = np.where(shadow[:, :, None], img * float(rng.uniform(0.52, 0.68)), img)
        haze = float(rng.uniform(0.0, 0.16))
        img = (1.0 - haze) * img + haze * 0.62

    img += rng.normal(0.0, 0.03 if not ood else 0.05, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32), lbl


def _gen_seg_ds(seed: int, n: int, ood: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pairs = [_render_street_scene(rng, ood) for _ in range(n)]
    return np.stack([p[0] for p in pairs], axis=0), np.stack([p[1] for p in pairs], axis=0)


def _compute_miou(pred: np.ndarray, true: np.ndarray, n_cls: int = 5) -> float:
    ious = []
    for c in range(n_cls):
        inter = int(np.sum((pred == c) & (true == c)))
        union = int(np.sum((pred == c) | (true == c)))
        if union > 0:
            ious.append(inter / union * 100.0)
    return float(np.mean(ious)) if ious else 0.0


@register_task
class VisionSegTask(BaseTask):
    name = "vision_seg"
    track = "vision"
    domain = "CamVid-Style Dense Semantic Segmentation (mIoU)"
    policy_class = "Segmenter"
    target_latency_ms = 1.2
    interface_hint = (
        "Define `class Segmenter` with `fit(self, X_train, Y_train)` and `predict(self, X) -> np.ndarray` "
        "of shape (N, 24, 24) int64 in 0..4 (0=Sky, 1=Building, 2=Road, 3=Foliage, 4=Vehicle). Metric: mIoU (%)."
    )
    kit = (
        "HeuristicKit [Dense Semantic Segmentation — Zero-NN]:\n"
        "1. Normalize local illumination / white-balance per image (divide by channel median or local box-filtered luminance!).\n"
        "2. Build per-pixel feature vectors: normalized `(y, x)` coords + chromaticity + 3x3 & 5x5 local mean/std/gradient.\n"
        "3. Solve closed-form Multi-Class Ridge over pixels and apply 3x3 spatial probability smoothing before argmax!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("miou", 0.0) < 70.0:
            return ["Per-pixel raw RGB collapses under shadows/white-balance! Normalize image illumination and add `(y, x)` + 3x3/5x5 patch statistics."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        if not _SEG_CACHE:
            _SEG_CACHE["train"] = _gen_seg_ds(9101, 80, ood=False)
            _SEG_CACHE["id"] = _gen_seg_ds(9102, 40, ood=False)
            _SEG_CACHE["ood"] = _gen_seg_ds(9199, 48, ood=True)
        X_tr, Y_tr = _SEG_CACHE["train"]
        X_ev, Y_ev = _SEG_CACHE[split]
        seg = cls()
        try:
            seg.fit(X_tr.copy(), Y_tr.copy())
            t0 = time.perf_counter()
            pr = np.asarray(seg.predict(X_ev.copy()), dtype=np.int64)
            dt = time.perf_counter() - t0
        except Exception as exc:
            return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
        if pr.shape != Y_ev.shape:
            return TaskEvalResult(self.name, split, error=f"Expected {Y_ev.shape}, got {pr.shape}")
        chunks = [_compute_miou(p, y) for p, y in zip(np.array_split(pr, 4), np.array_split(Y_ev, 4))]
        miou = _compute_miou(pr, Y_ev)
        return TaskEvalResult(
            self.name, split, miou, chunks, (dt / len(X_ev)) * 1000.0,
            {"miou": round(miou, 2), "pixel_acc": round(float(np.mean(pr == Y_ev) * 100.0), 2)},
        )
