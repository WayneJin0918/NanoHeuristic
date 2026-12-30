"""Studio-Grade Real-3D MuJoCo GPU-EGL Video, GIF & Telemetry Renderer for NanoHeuristic.

Renders dual-camera 3D ShadowHand rollouts (4x-MSAA studio main view + live object-tracking
Macro Contact PiP + TrueType telemetry HUD & completion gauge) to H.264 `.mp4` and `.gif`.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nanoheuristic.eval import load_solution_module
from nanoheuristic.tasks import TASK_REGISTRY
from nanoheuristic.tasks.mujoco_dex import _quat_angle_diff, flatten_obs, make_dex_env

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FONT_SANS = _REPO_ROOT / "assets" / "fonts" / "HankenGrotesk.ttf"
_FONT_MONO = _REPO_ROOT / "assets" / "fonts" / "JetBrainsMono.ttf"

_CAM_PRESETS: dict[str, dict[str, Any]] = {
    "adroit_door": {
        "main": {"lookat": (-0.04, -0.16, 0.30), "distance": 0.96, "azimuth": 134.0, "elevation": -23.0},
        "pip": {"lookat": (-0.08, -0.22, 0.30), "distance": 0.44, "azimuth": 58.0, "elevation": -18.0},
    },
    "adroit_hammer": {
        "main": {"lookat": (-0.04, -0.12, 0.17), "distance": 0.80, "azimuth": 138.0, "elevation": -25.0},
        "pip": {"lookat": (0.02, -0.18, 0.18), "distance": 0.36, "azimuth": 86.0, "elevation": -15.0},
    },
    "adroit_relocate": {
        "main": {"lookat": (0.00, -0.04, 0.23), "distance": 0.98, "azimuth": 135.0, "elevation": -26.0},
        "pip": {"lookat": (0.00, -0.02, 0.18), "distance": 0.42, "azimuth": 48.0, "elevation": -20.0},
    },
    "adroit_pen": {
        "main": {"lookat": (-0.01, -0.14, 0.19), "distance": 0.54, "azimuth": 135.0, "elevation": -24.0},
        "pip": {"lookat": (-0.01, -0.16, 0.18), "distance": 0.29, "azimuth": 54.0, "elevation": -15.0},
    },
    "dactyl_block": {
        "main": {"lookat": (1.00, 0.86, 0.17), "distance": 0.45, "azimuth": 140.0, "elevation": -29.0},
        "pip": {"lookat": (1.00, 0.87, 0.17), "distance": 0.24, "azimuth": 64.0, "elevation": -21.0},
    },
    "loco_hopper": {
        "main": {"lookat": (0.00, 0.00, 0.85), "distance": 2.95, "azimuth": 90.0, "elevation": -14.0},
        "pip": {"lookat": (0.00, 0.00, 0.35), "distance": 1.25, "azimuth": 115.0, "elevation": -12.0},
    },
}


def _load_font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _apply_studio_visuals(model: Any, task_name: str) -> None:
    """Apply visual-only studio 3-point lighting & cohesive slate floor styling (zero physics change)."""
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 640)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), 480)
    model.vis.headlight.ambient[:] = (0.38, 0.40, 0.45)
    model.vis.headlight.diffuse[:] = (0.82, 0.81, 0.78)
    model.vis.headlight.specular[:] = (0.36, 0.36, 0.40)
    if task_name == "dactyl_block":
        for gid in range(model.ngeom):
            rgba = model.geom_rgba[gid]
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE or (
                rgba[1] > 0.70 and rgba[1] > rgba[0] + 0.15
            ):
                model.geom_rgba[gid] = (0.12, 0.16, 0.23, 1.0)


def _replace_void_with_studio_gradient(rgb: np.ndarray) -> np.ndarray:
    """Replace pure pitch-black MuJoCo void pixels with a soft dark-slate studio backdrop."""
    void = (rgb[:, :, 0] <= 4) & (rgb[:, :, 1] <= 4) & (rgb[:, :, 2] <= 5)
    if not np.any(void):
        return rgb
    h, w, _ = rgb.shape
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = np.uint8(16 + 14 * t)
    bg[:, :, 1] = np.uint8(23 + 19 * t)
    bg[:, :, 2] = np.uint8(38 + 26 * t)
    out = rgb.copy()
    out[void] = bg[void]
    return out


def _make_mj_camera(cfg: dict[str, Any]) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(mujoco.MjModel.from_xml_string("<mujoco/>"), cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = cfg["lookat"]
    cam.distance = cfg["distance"]
    cam.azimuth = cfg["azimuth"]
    cam.elevation = cfg["elevation"]
    return cam


def _pip_focus_target(task_name: str, u: Any, obs: np.ndarray) -> np.ndarray:
    if task_name == "adroit_door":
        return np.asarray(obs[32:35], dtype=np.float64)
    if task_name == "adroit_hammer":
        return 0.5 * (u.data.site_xpos[u.tool_site_id].ravel() + u.data.site_xpos[u.target_obj_site_id].ravel())
    if task_name == "adroit_relocate":
        return u.data.xpos[u.obj_body_id].ravel().copy()
    if task_name == "adroit_pen":
        return np.asarray(obs[24:27], dtype=np.float64)
    if task_name == "loco_hopper":
        return u.data.xpos[u.model.body("foot").id].ravel().copy()
    return np.asarray(obs[153:156], dtype=np.float64)


def _pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font: Any, bg: tuple[int, int, int, int], border: tuple[int, int, int, int]) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 11, 6
    rect = [x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y]
    draw.rounded_rectangle(rect, radius=9, fill=bg, outline=border, width=1)
    draw.text((x + pad_x - bb[0], y + pad_y - bb[1]), text, fill=(248, 250, 252, 255), font=font)


def _draw_hud(
    frame_np: np.ndarray,
    pip_np: np.ndarray,
    title: str,
    metric_txt: str,
    ok: bool,
    prog: float,
) -> np.ndarray:
    clean_main = _replace_void_with_studio_gradient(frame_np)
    clean_pip = _replace_void_with_studio_gradient(pip_np)
    img = Image.fromarray(clean_main).convert("RGBA")
    w, h = img.size
    f_title = _load_font(_FONT_SANS, 13)
    f_mono = _load_font(_FONT_MONO, 12)
    f_micro = _load_font(_FONT_MONO, 10)

    pw, ph = int(w * 0.30), int(h * 0.30)
    pip = Image.fromarray(clean_pip).resize((pw, ph), Image.Resampling.LANCZOS)
    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=10, fill=255)

    bx, by = w - pw - 12, h - ph - 14
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    # Drop shadow + crisp border behind Macro Contact PiP
    od.rounded_rectangle([bx - 3, by - 3, bx + pw + 3, by + ph + 3], radius=12, fill=(15, 23, 42, 220))
    border_col = (34, 197, 94, 245) if ok else (226, 232, 240, 225)
    od.rounded_rectangle([bx - 2, by - 2, bx + pw + 2, by + ph + 2], radius=11, outline=border_col, width=2)

    # Top-left title pill
    _pill(od, 12, 11, title, f_title, (15, 23, 42, 212), (71, 85, 105, 180))

    # Bottom-left live telemetry pill
    m_bg = (21, 128, 61, 228) if ok else (15, 23, 42, 212)
    m_bd = (74, 222, 128, 240) if ok else (71, 85, 105, 180)
    _pill(od, 12, h - 40, metric_txt, f_mono, m_bg, m_bd)

    # Bottom progress gauge bar
    p_clamp = max(0.02, min(1.0, prog))
    od.rectangle([0, h - 4, w, h], fill=(15, 23, 42, 190))
    bar_col = (34, 197, 94, 245) if ok else (56, 189, 248, 230)
    od.rectangle([0, h - 4, int(w * p_clamp), h], fill=bar_col)

    img = Image.alpha_composite(img, ov)
    img.paste(pip, (bx, by), mask)

    # Micro badge on top-left corner of PiP
    ov2 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od2 = ImageDraw.Draw(ov2)
    bb = od2.textbbox((0, 0), "CONTACT CAM", font=f_micro)
    cw, ch = bb[2] - bb[0], bb[3] - bb[1]
    od2.rounded_rectangle([bx + 6, by + 6, bx + cw + 16, by + ch + 12], radius=5, fill=(15, 23, 42, 195))
    od2.text((bx + 11 - bb[0], by + 9 - bb[1]), "CONTACT CAM", fill=(203, 213, 225, 255), font=f_micro)
    return np.asarray(Image.alpha_composite(img, ov2).convert("RGB"))


def save_mp4(frames: list[np.ndarray], out_path: str | Path, fps: int = 24) -> None:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for idx, fr in enumerate(frames):
            Image.fromarray(fr).save(f"{td}/f_{idx:04d}.png")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps),
                "-i", f"{td}/f_%04d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "fast",
                "-movflags", "+faststart",
                str(out_p),
            ],
            check=True,
        )


def save_gif(frames: list[np.ndarray], out_path: str | Path, fps: int = 16) -> None:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f).quantize(colors=216, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    imgs[0].save(
        str(out_p), save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True
    )


def rollout_3d_with_telemetry(
    task_name: str,
    solution_path: str | Path,
    label: str = "",
    seed: int = 100,
    ood: bool = False,
    width: int = 528,
    height: int = 384,
    stride: int = 2,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Simulate & render a 3D ShadowHand episode + synchronized per-frame telemetry."""
    task = TASK_REGISTRY[task_name]
    mod = load_solution_module(solution_path)
    policy_cls, err = task.get_policy_cls(mod)
    if err or policy_cls is None:
        raise RuntimeError(err.error if err else "Missing Policy")

    env_id = getattr(task, "env_id")
    env, obs = make_dex_env(task_name, env_id, ood=ood, seed=seed)
    u = env.unwrapped
    _apply_studio_visuals(u.model, task_name)

    renderer = mujoco.Renderer(u.model, height=height, width=width)
    pip_renderer = mujoco.Renderer(u.model, height=180, width=240)

    preset = _CAM_PRESETS[task_name]
    cam_main = _make_mj_camera(preset["main"])
    cam_pip = _make_mj_camera(preset["pip"])
    pip_look = np.array(preset["pip"]["lookat"], dtype=np.float64)

    max_steps = 100 if task_name == "dactyl_block" else (300 if task_name == "loco_hopper" else 200)
    policy = policy_cls()
    if hasattr(policy, "reset"):
        policy.reset({"nu": u.model.nu, "max_steps": max_steps})

    base_lbl = label or Path(solution_path).parent.name
    split_tag = "" if ("[OOD]" in base_lbl or "[ID]" in base_lbl) else (" [OOD]" if ood else " [ID]")
    title = f"{task_name} · {base_lbl}{split_tag}"

    init_nail_d = (
        float(np.linalg.norm(u.data.site_xpos[u.target_obj_site_id] - u.data.site_xpos[u.goal_site_id]))
        if task_name == "adroit_hammer"
        else 0.09
    )
    init_rot = max(0.25, _quat_angle_diff(obs[156:160], obs[163:167])) if task_name == "dactyl_block" else 1.0

    frames: list[np.ndarray] = []
    telemetry: list[dict[str, Any]] = []
    ever_ok = False

    for step in range(max_steps):
        act = np.clip(np.asarray(policy.act(obs.copy(), step), dtype=np.float64).reshape(-1), -1.0, 1.0)
        raw_obs, _, term, trunc, info = env.step(act)
        obs = flatten_obs(raw_obs)

        pip_look = 0.78 * pip_look + 0.22 * _pip_focus_target(task_name, u, obs)
        cam_pip.lookat[:] = pip_look
        if task_name == "loco_hopper":
            cam_main.lookat[0] = float(u.data.qpos[0]) + 0.25

        ok_now = bool(info.get("success", False) or float(info.get("is_success", 0.0)) > 0.5)
        if task_name == "dactyl_block":
            ok_now = ok_now or (_quat_angle_diff(obs[156:160], obs[163:167]) < 0.12)
        elif task_name == "loco_hopper":
            ok_now = float(u.data.qpos[0]) >= 3.2
        ever_ok = ever_ok or ok_now

        if step % stride == 0 or step == max_steps - 1:
            renderer.update_scene(u.data, camera=cam_main)
            main_img = renderer.render().copy()
            pip_renderer.update_scene(u.data, camera=cam_pip)
            pip_img = pip_renderer.render().copy()

            if task_name == "adroit_door":
                val = float(u.data.qpos[u.door_hinge_addrs])
                prog = max(0.0, min(1.0, val / 1.35))
                ok_disp = ok_now or val >= 1.35
                metric = f"t={step:03d} | hinge {val:.2f}/1.35 rad" + (" [OPEN]" if ok_disp else "")
            elif task_name == "adroit_hammer":
                val = float(np.linalg.norm(u.data.site_xpos[u.target_obj_site_id] - u.data.site_xpos[u.goal_site_id])) * 1000.0
                prog = max(0.0, min(1.0, 1.0 - max(0.0, val / 1000.0 - 0.008) / max(init_nail_d - 0.008, 1e-4)))
                ok_disp = ever_ok or val <= 9.5
                metric = f"t={step:03d} | nail gap {val:.1f} mm" + (" [DRIVEN]" if ok_disp else "")
            elif task_name == "adroit_relocate":
                val = float(np.linalg.norm(obs[36:39])) * 100.0
                prog = max(0.0, min(1.0, 1.0 - max(0.0, val - 3.0) / 35.0))
                ok_disp = ok_now
                metric = f"t={step:03d} | goal dist {val:.1f} cm" + (" [HELD]" if ok_disp else "")
            elif task_name == "adroit_pen":
                val = float(np.dot(obs[33:36], obs[36:39]))
                dropped = float(obs[26]) < 0.075
                prog = 0.0 if dropped else max(0.0, min(1.0, (val + 0.5) / 1.45))
                ok_disp = ok_now and not dropped
                tag = " [DROPPED]" if dropped else (" [ALIGNED]" if ok_disp else "")
                metric = f"t={step:03d} | cos_sim {val:+.2f}/0.95{tag}"
            elif task_name == "loco_hopper":
                val = float(u.data.qpos[0])
                prog = max(0.0, min(1.0, val / 4.5))
                ok_disp = ok_now
                metric = f"t={step:03d} | hop x={val:.2f} m" + (" [HOPPING]" if ok_disp else "")
            else:
                ang = _quat_angle_diff(obs[156:160], obs[163:167])
                val = math.degrees(ang)
                prog = max(0.0, min(1.0, 1.0 - max(0.0, ang - 0.08) / init_rot))
                ok_disp = ok_now
                metric = f"t={step:03d} | Z-err {val:.1f} deg" + (" [ALIGNED]" if ok_disp else "")

            frames.append(_draw_hud(main_img, pip_img, title, metric, ok_disp, prog))
            telemetry.append({"step": step, "val": round(val, 3), "prog": round(prog * 100.0, 1), "ok": bool(ok_disp)})

        if term or trunc:
            break

    renderer.close()
    pip_renderer.close()
    env.close()
    return frames, telemetry


def rollout_3d_frames(
    task_name: str,
    solution_path: str | Path,
    label: str = "",
    seed: int = 100,
    ood: bool = False,
    width: int = 528,
    height: int = 384,
    stride: int = 2,
) -> list[np.ndarray]:
    """Simulate & render a 3D ShadowHand episode returning RGB frames."""
    frames, _ = rollout_3d_with_telemetry(
        task_name, solution_path, label=label, seed=seed, ood=ood, width=width, height=height, stride=stride
    )
    return frames


def render_side_by_side(
    task_name: str,
    left_sol: str | Path,
    right_sol: str | Path,
    out_mp4: str | Path,
    left_label: str = "Nano Baseline (8 SLOC)",
    right_label: str = "Pure-Code Oracle (0-NN)",
    seed: int = 100,
    ood: bool = False,
    width: int = 528,
    height: int = 384,
) -> Path:
    """Render synchronized HD side-by-side 3D MuJoCo comparison MP4 (`Baseline` vs `Oracle`)."""
    f_left = rollout_3d_frames(task_name, left_sol, label=left_label, seed=seed, ood=ood, width=width, height=height)
    f_right = rollout_3d_frames(task_name, right_sol, label=right_label, seed=seed, ood=ood, width=width, height=height)
    n = max(len(f_left), len(f_right))
    sep = np.full((height, 2, 3), (51, 65, 85), dtype=np.uint8)
    merged = [
        np.concatenate([f_left[min(i, len(f_left) - 1)], sep, f_right[min(i, len(f_right) - 1)]], axis=1)
        for i in range(n)
    ]
    save_mp4(merged, out_mp4, fps=24)
    return Path(out_mp4)
