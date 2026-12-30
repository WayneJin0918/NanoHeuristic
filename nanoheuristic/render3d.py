"""High-Clarity Real-3D MuJoCo GPU-EGL Video & GIF Renderer for NanoHeuristic.

Renders multi-camera 3D ShadowHand rollouts (main studio camera + rounded close-up contact PiP
+ crisp telemetry pills) to browser-native H.264 `.mp4` and `.gif`.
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

# Tailored 3D studio main camera + close-up contact PiP camera per ShadowHand benchmark
_CAM_PRESETS: dict[str, dict[str, Any]] = {
    "adroit_door": {
        "main": {"lookat": (-0.02, -0.18, 0.28), "distance": 0.92, "azimuth": 132.0, "elevation": -24.0},
        "pip": {"lookat": (-0.08, -0.22, 0.30), "distance": 0.42, "azimuth": 62.0, "elevation": -18.0},
    },
    "adroit_hammer": {
        "main": {"lookat": (-0.04, -0.12, 0.16), "distance": 0.78, "azimuth": 138.0, "elevation": -26.0},
        "pip": {"lookat": (0.02, -0.18, 0.18), "distance": 0.36, "azimuth": 88.0, "elevation": -15.0},
    },
    "adroit_relocate": {
        "main": {"lookat": (0.00, -0.05, 0.18), "distance": 0.85, "azimuth": 135.0, "elevation": -28.0},
        "pip": {"lookat": (0.02, 0.02, 0.22), "distance": 0.44, "azimuth": 48.0, "elevation": -20.0},
    },
    "adroit_pen": {
        "main": {"lookat": (-0.01, -0.14, 0.18), "distance": 0.52, "azimuth": 135.0, "elevation": -25.0},
        "pip": {"lookat": (-0.01, -0.16, 0.17), "distance": 0.28, "azimuth": 55.0, "elevation": -15.0},
    },
    "dactyl_block": {
        "main": {"lookat": (1.00, 0.86, 0.17), "distance": 0.44, "azimuth": 140.0, "elevation": -30.0},
        "pip": {"lookat": (1.00, 0.87, 0.17), "distance": 0.24, "azimuth": 65.0, "elevation": -22.0},
    },
}


def _make_mj_camera(cfg: dict[str, Any]) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(mujoco.MjModel.from_xml_string("<mujoco/>"), cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = cfg["lookat"]
    cam.distance = cfg["distance"]
    cam.azimuth = cfg["azimuth"]
    cam.elevation = cfg["elevation"]
    return cam


def _draw_hud(
    frame_np: np.ndarray,
    pip_np: np.ndarray,
    title: str,
    metric_txt: str,
    ok: bool,
) -> np.ndarray:
    img = Image.fromarray(frame_np).convert("RGBA")
    w, h = img.size
    font = ImageFont.load_default()

    # Paste rounded close-up PiP in bottom-right
    pw, ph = int(w * 0.29), int(h * 0.29)
    pip = Image.fromarray(pip_np).resize((pw, ph), Image.Resampling.LANCZOS)
    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=8, fill=255)

    bx, by = w - pw - 10, h - ph - 10
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle([bx - 2, by - 2, bx + pw + 2, by + ph + 2], radius=10, fill=(255, 255, 255, 215))
    # Top-left title pill
    od.rounded_rectangle([10, 10, 10 + len(title) * 6 + 18, 30], radius=10, fill=(15, 23, 42, 195))
    od.text((18, 15), title, fill=(255, 255, 255, 255), font=font)
    # Bottom-left live telemetry pill
    pill_bg = (22, 163, 74, 215) if ok else (30, 41, 59, 195)
    od.rounded_rectangle([10, h - 30, 10 + len(metric_txt) * 6 + 18, h - 10], radius=10, fill=pill_bg)
    od.text((18, h - 25), metric_txt, fill=(255, 255, 255, 255), font=font)

    img = Image.alpha_composite(img, ov)
    img.paste(pip, (bx, by), mask)
    return np.asarray(img.convert("RGB"))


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
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "fast",
                "-movflags", "+faststart",
                str(out_p),
            ],
            check=True,
        )


def save_gif(frames: list[np.ndarray], out_path: str | Path, fps: int = 16) -> None:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f).quantize(colors=192, dither=Image.Dither.NONE) for f in frames]
    imgs[0].save(
        str(out_p), save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True
    )


def rollout_3d_frames(
    task_name: str,
    solution_path: str | Path,
    label: str = "",
    seed: int = 100,
    ood: bool = False,
    width: int = 448,
    height: int = 336,
    stride: int = 2,
) -> list[np.ndarray]:
    """Simulate & render a 3D ShadowHand episode with main + close-up PiP cameras."""
    task = TASK_REGISTRY[task_name]
    mod = load_solution_module(solution_path)
    policy_cls, err = task.get_policy_cls(mod)
    if err or policy_cls is None:
        raise RuntimeError(err.error if err else "Missing Policy")

    env_id = getattr(task, "env_id")
    env, obs = make_dex_env(task_name, env_id, ood=ood, seed=seed)
    u = env.unwrapped
    renderer = mujoco.Renderer(u.model, height=height, width=width)
    pip_renderer = mujoco.Renderer(u.model, height=160, width=212)

    preset = _CAM_PRESETS[task_name]
    cam_main = _make_mj_camera(preset["main"])
    cam_pip = _make_mj_camera(preset["pip"])

    max_steps = 100 if task_name == "dactyl_block" else 200
    policy = policy_cls()
    if hasattr(policy, "reset"):
        policy.reset({"nu": u.model.nu, "max_steps": max_steps})

    frames: list[np.ndarray] = []
    title = f"{task_name} | {label or Path(solution_path).parent.name}" + (" [OOD]" if ood else " [ID]")

    for step in range(max_steps):
        act = np.clip(np.asarray(policy.act(obs.copy(), step), dtype=np.float64).reshape(-1), -1.0, 1.0)
        raw_obs, _, term, trunc, info = env.step(act)
        obs = flatten_obs(raw_obs)

        if step % stride == 0 or step == max_steps - 1:
            renderer.update_scene(u.data, camera=cam_main)
            main_img = renderer.render().copy()
            pip_renderer.update_scene(u.data, camera=cam_pip)
            pip_img = pip_renderer.render().copy()

            ok = bool(info.get("success", False) or float(info.get("is_success", 0.0)) > 0.5)
            if task_name == "adroit_door":
                ang = float(u.data.qpos[u.door_hinge_addrs])
                metric = f"step {step:03d} | hinge {ang:.2f}/1.35 rad" + (" [OPEN]" if ok else "")
            elif task_name == "adroit_hammer":
                nd = float(np.linalg.norm(u.data.site_xpos[u.target_obj_site_id] - u.data.site_xpos[u.goal_site_id]))
                metric = f"step {step:03d} | nail gap {nd*1000:.1f} mm" + (" [DRIVEN]" if ok else "")
            elif task_name == "adroit_relocate":
                gd = float(np.linalg.norm(obs[36:39]))
                metric = f"step {step:03d} | 3D goal dist {gd*100:.1f} cm" + (" [HELD]" if ok else "")
            elif task_name == "adroit_pen":
                sim = float(np.dot(obs[33:36], obs[36:39]))
                metric = f"step {step:03d} | cos_sim {sim:.2f}/0.95" + (" [ALIGNED]" if ok else "")
            else:
                ang = _quat_angle_diff(obs[156:160], obs[163:167])
                ok = ok or (ang < 0.12)
                metric = f"step {step:03d} | Z-err {math.degrees(ang):.1f} deg" + (" [ALIGNED]" if ok else "")

            frames.append(_draw_hud(main_img, pip_img, title, metric, ok))

        if term or trunc:
            break

    renderer.close()
    pip_renderer.close()
    env.close()
    return frames


def render_side_by_side(
    task_name: str,
    left_sol: str | Path,
    right_sol: str | Path,
    out_mp4: str | Path,
    left_label: str = "Nano Baseline",
    right_label: str = "Pure-Code Oracle",
    seed: int = 100,
    ood: bool = False,
) -> Path:
    """Render synchronized side-by-side 3D MuJoCo comparison MP4 (`Baseline` vs `Oracle`)."""
    f_left = rollout_3d_frames(task_name, left_sol, label=left_label, seed=seed, ood=ood, width=416, height=320)
    f_right = rollout_3d_frames(task_name, right_sol, label=right_label, seed=seed, ood=ood, width=416, height=320)
    n = max(len(f_left), len(f_right))
    merged = [
        np.concatenate([f_left[min(i, len(f_left) - 1)], f_right[min(i, len(f_right) - 1)]], axis=1)
        for i in range(n)
    ]
    save_mp4(merged, out_mp4, fps=24)
    return Path(out_mp4)
