"""Studio-Grade Real-3D MuJoCo GPU-EGL Duel Renderer (`Trained PyTorch Neural Policy` vs `Pure Heuristic Code`).

Supports all 9 Real-3D MuJoCo Robotics Arenas (`franka_kitchen` 9-DoF 3D Panda Kitchen, `ant_maze_nav` 8-DoF 3D
Quadruped Cyber-Labyrinth, `humanoid_run` 17-DoF 3D Humanoid, `cheetah_sprint`, `walker_biped`, `adroit_door`,
`adroit_hammer`, `adroit_relocate`, `dactyl_tactile`), with high-contrast dark-studio lighting and broadcast HUDs.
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
from nanoheuristic.tasks import TASK_REGISTRY, get_nn_opponent
from nanoheuristic.tasks.robotics_3d import (
    flatten_obs,
    get_mj_model_data,
    make_robotics_env,
    make_robotics_nn_policy,
    quat_angle_diff,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FONT_SANS = _REPO_ROOT / "assets" / "fonts" / "HankenGrotesk.ttf"
_FONT_MONO = _REPO_ROOT / "assets" / "fonts" / "JetBrainsMono.ttf"

SHOWCASE_SEEDS: dict[str, int] = {
    "franka_kitchen": 1000,
    "ant_maze_nav": 1002,
    "humanoid_run": 1015,
    "cheetah_sprint": 1011,
    "walker_biped": 1023,
    "adroit_door": 1002,
    "adroit_hammer": 1015,
    "adroit_relocate": 1005,
    "dactyl_tactile": 1022,
}

OOD_BADGES: dict[str, str] = {
    "franka_kitchen": "OOD: 2.5x STIFF JOINTS",
    "ant_maze_nav": "OOD: CROSS-WALL U-TURN",
    "humanoid_run": "OOD: 25N 3D TORSO SHOVE",
    "cheetah_sprint": "OOD: +32% LOAD & SLICK",
    "walker_biped": "OOD: +32% LOAD & SLICK",
    "adroit_door": "OOD: 2.2x STIFF LATCH",
    "adroit_hammer": "OOD: 1.4x HEAVY HAMMER",
    "adroit_relocate": "OOD: HEAVY SLICK SPHERE",
    "dactyl_tactile": "OOD: HEAVY SLICK CUBE",
}

_CAM_PRESETS: dict[str, dict[str, Any]] = {
    "franka_kitchen": {
        "main": {"lookat": (-0.22, 0.48, 2.06), "distance": 1.96, "azimuth": 128.0, "elevation": -19.0},
        "pip": {"lookat": (-0.30, 0.56, 1.88), "distance": 0.88, "azimuth": 88.0, "elevation": -16.0},
    },
    "ant_maze_nav": {
        "main": {"lookat": (0.0, -0.25, 0.40), "distance": 15.0, "azimuth": 90.0, "elevation": -58.0},
        "pip": {"lookat": (0.0, 0.0, 0.55), "distance": 3.4, "azimuth": 115.0, "elevation": -36.0},
    },
    "humanoid_run": {
        "main": {"lookat": (0.0, 0.0, 1.02), "distance": 3.15, "azimuth": 122.0, "elevation": -15.0},
        "pip": {"lookat": (0.0, 0.0, 0.55), "distance": 1.65, "azimuth": 88.0, "elevation": -12.0},
    },
    "cheetah_sprint": {
        "main": {"lookat": (0.0, 0.0, 0.45), "distance": 2.85, "azimuth": 90.0, "elevation": -14.0},
        "pip": {"lookat": (0.0, 0.0, 0.25), "distance": 1.45, "azimuth": 115.0, "elevation": -12.0},
    },
    "walker_biped": {
        "main": {"lookat": (0.0, 0.0, 0.90), "distance": 3.05, "azimuth": 90.0, "elevation": -14.0},
        "pip": {"lookat": (0.0, 0.0, 0.35), "distance": 1.40, "azimuth": 116.0, "elevation": -12.0},
    },
    "adroit_door": {
        "main": {"lookat": (-0.04, -0.16, 0.30), "distance": 0.94, "azimuth": 134.0, "elevation": -23.0},
        "pip": {"lookat": (-0.08, -0.22, 0.30), "distance": 0.42, "azimuth": 58.0, "elevation": -18.0},
    },
    "adroit_hammer": {
        "main": {"lookat": (-0.04, -0.12, 0.17), "distance": 0.78, "azimuth": 138.0, "elevation": -25.0},
        "pip": {"lookat": (0.02, -0.18, 0.18), "distance": 0.35, "azimuth": 86.0, "elevation": -15.0},
    },
    "adroit_relocate": {
        "main": {"lookat": (0.00, -0.04, 0.23), "distance": 0.95, "azimuth": 135.0, "elevation": -26.0},
        "pip": {"lookat": (0.00, -0.02, 0.18), "distance": 0.40, "azimuth": 48.0, "elevation": -20.0},
    },
    "dactyl_tactile": {
        "main": {"lookat": (1.00, 0.86, 0.17), "distance": 0.44, "azimuth": 140.0, "elevation": -29.0},
        "pip": {"lookat": (1.00, 0.87, 0.17), "distance": 0.23, "azimuth": 64.0, "elevation": -21.0},
    },
}


def _load_font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.truetype(str(path), size=size) if path.exists() else ImageFont.load_default()


def _apply_studio_visuals(model: Any, task_name: str) -> None:
    """Apply dark-obsidian high-contrast studio materials so robots & manipulated objects never wash out."""
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 800)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), 600)
    model.vis.headlight.ambient[:] = (0.31, 0.34, 0.40)
    model.vis.headlight.diffuse[:] = (0.74, 0.75, 0.78)
    model.vis.headlight.specular[:] = (0.38, 0.40, 0.46)

    # Disable harsh white floor reflection / textures on blinding table/kitchen surfaces
    if task_name == "dactyl_tactile":
        for gid in range(model.ngeom):
            rgba = model.geom_rgba[gid]
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE or (rgba[1] > 0.70 and rgba[1] > rgba[0] + 0.15):
                model.geom_rgba[gid] = (0.07, 0.10, 0.16, 1.0)
    elif task_name == "ant_maze_nav":
        for gid in range(model.ngeom):
            nm = model.geom(gid).name or ""
            if "block" in nm:
                model.geom_rgba[gid] = (0.13, 0.20, 0.32, 1.0)
            elif model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
                model.geom_rgba[gid] = (0.06, 0.09, 0.15, 1.0)
            elif "target" in nm:
                model.geom_rgba[gid] = (0.06, 0.94, 0.68, 1.0)
        for sid in range(model.nsite):
            if "target" in (model.site(sid).name or ""):
                model.site_rgba[sid] = (0.06, 0.94, 0.68, 0.96)
    elif task_name == "franka_kitchen":
        # Turn blinding white kitchen marble/walls into dark obsidian-gunmetal so the white Panda arm pops!
        for mid in range(model.nmat):
            mname = (model.mat(mid).name or "").lower()
            if "panda" not in mname and "white" not in mname:
                model.mat_texid[mid] = -1
            if any(k in mname for k in ("counter", "marble", "wall", "floor", "wood", "cab")):
                model.mat_texid[mid] = -1
                model.mat_rgba[mid] = (0.15, 0.20, 0.29, 1.0)
        for gid in range(model.ngeom):
            bname = (model.body(model.geom_bodyid[gid]).name or "").lower()
            gname = (model.geom(gid).name or "").lower()
            if any(k in bname for k in ("panda", "hand", "finger", "link")):
                continue
            if "kettle" in bname or "kettle" in gname:
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = (0.22, 0.74, 0.97, 1.0)
            elif "micro" in bname or "micro" in gname:
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = (0.78, 0.48, 0.20, 1.0)
            elif "slide" in bname or "hinge" in bname:
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = (0.16, 0.62, 0.56, 1.0)
            else:
                model.geom_matid[gid] = -1
                if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
                    model.geom_rgba[gid] = (0.06, 0.09, 0.14, 1.0)
                else:
                    model.geom_rgba[gid] = (0.13, 0.17, 0.25, 1.0)
    elif task_name in ("adroit_door", "adroit_hammer", "adroit_relocate"):
        # Replace blinding white marble tabletop with dark anodized obsidian slate!
        for mid in range(model.nmat):
            mname = (model.mat(mid).name or "").lower()
            if any(k in mname for k in ("table", "ground", "floor", "marble")):
                model.mat_texid[mid] = -1
                model.mat_rgba[mid] = (0.09, 0.13, 0.20, 1.0)
        for gid in range(model.ngeom):
            bname = (model.body(model.geom_bodyid[gid]).name or "").lower()
            gname = (model.geom(gid).name or "").lower()
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE or "table" in bname or "table" in gname:
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = (0.09, 0.13, 0.20, 1.0)
            elif task_name == "adroit_relocate" and ("object" in bname or "obj" in gname):
                model.geom_rgba[gid] = (0.22, 0.74, 0.98, 1.0)
        if task_name == "adroit_relocate":
            for sid in range(model.nsite):
                if "target" in (model.site(sid).name or "").lower():
                    model.site_rgba[sid] = (0.06, 0.92, 0.64, 0.52)
    elif task_name in ("humanoid_run", "cheetah_sprint", "walker_biped"):
        for mid in range(model.nmat):
            model.mat_reflectance[mid] = min(float(model.mat_reflectance[mid]), 0.08)
        if task_name != "cheetah_sprint":
            for gid in range(model.ngeom):
                if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
                    model.geom_rgba[gid] = (0.52, 0.58, 0.68, 1.0)


def _replace_void_with_obsidian_gradient(rgb: np.ndarray) -> np.ndarray:
    void = ((rgb[:, :, 0] <= 4) & (rgb[:, :, 1] <= 4) & (rgb[:, :, 2] <= 6)) | (
        (rgb[:, :, 1] >= 180) & (rgb[:, :, 1].astype(np.int16) - rgb[:, :, 0].astype(np.int16) >= 45)
    )
    if not np.any(void):
        return rgb
    h, w, _ = rgb.shape
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = np.uint8(8 + 10 * t)
    bg[:, :, 1] = np.uint8(12 + 14 * t)
    bg[:, :, 2] = np.uint8(21 + 22 * t)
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


def _pip_focus_target(task_name: str, u: Any, mj_data: Any, obs: np.ndarray) -> np.ndarray:
    if task_name == "franka_kitchen":
        if float(obs[31]) > -0.74:
            return np.array([-0.64, 0.50, 1.80], dtype=np.float64)
        if float(np.linalg.norm(obs[32:34] - np.array([-0.23, 0.75]))) > 0.07:
            return np.array([float(obs[32]), float(obs[33]), 1.78], dtype=np.float64)
        return np.array([0.08, 0.60, 2.55], dtype=np.float64)
    if task_name == "ant_maze_nav":
        return np.array([float(obs[105]), float(obs[106]), 0.55], dtype=np.float64)
    if task_name == "adroit_door":
        return np.asarray(obs[32:35], dtype=np.float64)
    if task_name == "adroit_hammer":
        return 0.5 * (mj_data.site_xpos[u.tool_site_id].ravel() + mj_data.site_xpos[u.target_obj_site_id].ravel())
    if task_name == "adroit_relocate":
        return mj_data.xpos[u.obj_body_id].ravel().copy()
    if task_name == "dactyl_tactile":
        return np.asarray(obs[153:156], dtype=np.float64)
    pos = mj_data.xpos[1].ravel().copy()
    pos[2] = max(0.35, pos[2] * 0.6)
    return pos


def _draw_status_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int, ok: bool, color: tuple[int, int, int, int]) -> None:
    """Draw a crisp vector checkmark or X inside a subtle circular badge (zero font-glyph dependency)."""
    r = 7
    bg = (16, 185, 129, 55) if ok else (244, 63, 94, 55)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=bg, outline=color, width=1)
    if ok:
        draw.line([(cx - 3.5, cy + 0.2), (cx - 1.0, cy + 3.0), (cx + 4.0, cy - 3.0)], fill=color, width=2)
    else:
        draw.line([(cx - 3, cy - 3), (cx + 3, cy + 3)], fill=color, width=2)
        draw.line([(cx + 3, cy - 3), (cx - 3, cy + 3)], fill=color, width=2)


def _pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: Any,
    bg: tuple[int, int, int, int],
    border: tuple[int, int, int, int],
    fg: tuple[int, int, int, int] = (248, 250, 252, 255),
    icon_ok: bool | None = None,
) -> int:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_l = 28 if icon_ok is not None else 11
    px, py = 11, 6
    tot_w = pad_l + tw + px
    tot_h = th + 2 * py
    draw.rounded_rectangle([x, y, x + tot_w, y + tot_h], radius=8, fill=bg, outline=border, width=1)
    if icon_ok is not None:
        ic_col = (110, 231, 183, 255) if icon_ok else (253, 164, 175, 255)
        _draw_status_icon(draw, x + 14, y + tot_h // 2, icon_ok, ic_col)
    draw.text((x + pad_l - bb[0], y + py - bb[1]), text, fill=fg, font=font)
    return tot_w


def _draw_hud(
    frame_np: np.ndarray,
    pip_np: np.ndarray,
    title: str,
    ood_badge: str,
    metric_txt: str,
    ok: bool,
    prog: float,
    is_nn: bool = False,
    push_active: bool = False,
    verdict_stamp: str = "",
) -> np.ndarray:
    clean_main = _replace_void_with_obsidian_gradient(frame_np)
    clean_pip = _replace_void_with_obsidian_gradient(pip_np)
    img = Image.fromarray(clean_main).convert("RGBA")
    w, h = img.size
    f_title = _load_font(_FONT_MONO, 11)
    f_mono = _load_font(_FONT_MONO, 12)
    f_micro = _load_font(_FONT_MONO, 10)
    f_verdict = _load_font(_FONT_MONO, 13)

    pw, ph = int(w * 0.27), int(h * 0.27)
    pip = Image.fromarray(clean_pip).resize((pw, ph), Image.Resampling.LANCZOS)
    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=9, fill=255)

    bx, by = w - pw - 12, h - ph - 15
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    # Top subtle dark gradient vignette so header pills are 100% legible on any scene
    for yy in range(56):
        alpha = int(155 * (1.0 - yy / 56.0))
        od.line([(0, yy), (w, yy)], fill=(5, 8, 15, alpha))
    for yy in range(h - 58, h):
        alpha = int(175 * ((yy - (h - 58)) / 58.0))
        od.line([(0, yy), (w, yy)], fill=(5, 8, 15, alpha))

    accent = (244, 63, 94, 245) if is_nn else ((16, 185, 129, 245) if ok else (56, 189, 248, 235))
    od.rounded_rectangle([bx - 3, by - 3, bx + pw + 3, by + ph + 3], radius=11, fill=(7, 9, 14, 230))
    od.rounded_rectangle([bx - 2, by - 2, bx + pw + 2, by + ph + 2], radius=10, outline=accent, width=2)

    t_bg = (48, 12, 24, 230) if is_nn else (7, 34, 27, 230)
    t_bd = (244, 63, 94, 220) if is_nn else (16, 185, 129, 220)
    _pill(od, 10, 10, title, f_title, t_bg, t_bd, icon_ok=not is_nn)

    if ood_badge:
        bb_o = od.textbbox((0, 0), ood_badge, font=f_micro)
        ow = (bb_o[2] - bb_o[0]) + 18
        _pill(od, w - ow - 10, 11, ood_badge, f_micro, (15, 23, 42, 220), (56, 189, 248, 125), (186, 230, 253, 255))

    if push_active:
        _pill(od, 10, 42, ">> 25N 3D LATERAL TORSO SHOVE <<", f_micro, (153, 27, 27, 240), (252, 165, 165, 255), (255, 241, 242, 255))

    if verdict_stamp:
        v_bg = (88, 14, 30, 235) if is_nn else (6, 78, 59, 238)
        v_bd = (251, 113, 133, 255) if is_nn else (52, 211, 153, 255)
        v_fg = (255, 228, 230, 255) if is_nn else (209, 250, 229, 255)
        _pill(od, 10, 42 if not push_active else 70, verdict_stamp, f_verdict, v_bg, v_bd, v_fg, icon_ok=not is_nn)

    m_bg = (36, 10, 20, 232) if (is_nn and not ok) else ((6, 78, 59, 235) if ok else (9, 14, 24, 232))
    _pill(od, 10, h - 42, metric_txt, f_mono, m_bg, accent, icon_ok=ok if not is_nn else False)

    p_clamp = max(0.02, min(1.0, prog))
    od.rectangle([0, h - 5, w, h], fill=(15, 23, 42, 220))
    od.rectangle([0, h - 5, int(w * p_clamp), h], fill=accent)

    img = Image.alpha_composite(img, ov)
    img.paste(pip, (bx, by), mask)

    ov2 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od2 = ImageDraw.Draw(ov2)
    bb = od2.textbbox((0, 0), "CLOSE-UP", font=f_micro)
    od2.rounded_rectangle([bx + 6, by + 6, bx + (bb[2] - bb[0]) + 14, by + (bb[3] - bb[1]) + 10], radius=5, fill=(7, 9, 14, 215))
    od2.text((bx + 13 - bb[0], by + 11 - bb[1]), "CLOSE-UP", fill=(203, 213, 225, 255), font=f_micro)
    return np.asarray(Image.alpha_composite(img, ov2).convert("RGB"))


def save_mp4(frames: list[np.ndarray], out_path: str | Path, fps: int = 25) -> None:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for idx, fr in enumerate(frames):
            Image.fromarray(fr).save(f"{td}/f_{idx:04d}.png")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                "-i", f"{td}/f_%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "19", "-preset", "fast", "-movflags", "+faststart", str(out_p),
            ],
            check=True,
        )


def save_gif(frames: list[np.ndarray], out_path: str | Path, fps: int = 18) -> None:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f).quantize(colors=216, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    imgs[0].save(str(out_p), save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)


def rollout_3d_frames(
    task_name: str,
    solution_path: str | Path | None = None,
    use_nn: bool = False,
    label: str = "",
    seed: int | None = None,
    ood: bool = True,
    width: int = 528,
    height: int = 384,
    stride: int = 2,
    clean_plate: bool = False,
    orbit_deg: float = 0.0,
) -> list[np.ndarray]:
    """Simulate & render a 3D MuJoCo episode using either Pure Code or the Trained PyTorch Neural Policy."""
    task = TASK_REGISTRY[task_name]
    env_id = getattr(task, "env_id")
    max_steps = 360 if (task_name == "franka_kitchen" and not clean_plate) else getattr(task, "max_steps", 200)
    act_lim = getattr(task, "act_limit", 1.0)
    eff_seed = SHOWCASE_SEEDS.get(task_name, 1002) if seed is None else seed
    nn_rec = get_nn_opponent(task_name)

    if use_nn:
        policy = make_robotics_nn_policy(task_name)
        title = label or f"PYTORCH NN · {nn_rec['params']//1000}K PARAMS ({nn_rec['weight_bytes']//1024} KB)"
    else:
        assert solution_path is not None
        src_bytes = len(Path(solution_path).read_bytes())
        comp_x = max(1, int(round(nn_rec["weight_bytes"] / max(src_bytes, 1))))
        mod = load_solution_module(solution_path)
        policy_cls, err = task.get_policy_cls(mod)
        if err or policy_cls is None:
            raise RuntimeError(err.error if err else "Missing Policy")
        policy = policy_cls()
        title = label or f"PURE CODE · {src_bytes/1024:.1f} KB ({comp_x}x SMALLER)"

    env, obs, meta = make_robotics_env(task_name, env_id, ood=ood, seed=eff_seed)
    u = env.unwrapped
    mj_model, mj_data = get_mj_model_data(env)
    _apply_studio_visuals(mj_model, task_name)
    if hasattr(policy, "reset"):
        policy.reset({"nu": mj_model.nu, "max_steps": max_steps})

    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    pip_renderer = None if clean_plate else mujoco.Renderer(mj_model, height=180, width=240)

    preset = _CAM_PRESETS[task_name]
    cam_main = _make_mj_camera(preset["main"])
    cam_pip = _make_mj_camera(preset["pip"])
    pip_look = np.array(preset["pip"]["lookat"], dtype=np.float64)
    base_az = preset["main"]["azimuth"]

    init_nail_d = float(np.linalg.norm(mj_data.site_xpos[u.target_obj_site_id] - mj_data.site_xpos[u.goal_site_id])) if task_name == "adroit_hammer" else 0.09
    init_rot = max(0.25, quat_angle_diff(obs[156:160], obs[163:167])) if task_name == "dactyl_tactile" else 1.0
    fixed_goal = obs[107:109].copy() if task_name == "ant_maze_nav" else None
    init_maze_d = max(1.5, float(np.linalg.norm(obs[105:107] - fixed_goal))) if fixed_goal is not None else 1.0
    kitchen_done: set[str] = set()
    ood_badge = OOD_BADGES.get(task_name, "OOD SHIFT") if ood else "CLEAN ID"

    frames: list[np.ndarray] = []
    tot_rew, ever_ok, toppled = 0.0, False, False
    step_env = u if task_name == "franka_kitchen" else env

    for step in range(max_steps):
        push_now = False
        if task_name == "humanoid_run" and ood:
            if 80 <= step <= 100 or 210 <= step <= 230:
                mj_data.xfrc_applied[1, 0] = meta["push_mag"] * math.cos(meta["push_ang"])
                mj_data.xfrc_applied[1, 1] = meta["push_mag"] * math.sin(meta["push_ang"])
                push_now = True
            else:
                mj_data.xfrc_applied[1, :3] = 0.0

        act = np.clip(np.asarray(policy.act(obs.copy(), step), dtype=np.float64).reshape(-1), -act_lim, act_lim)
        raw_obs, rew, term, trunc, info = step_env.step(act)
        obs = flatten_obs(raw_obs)
        if fixed_goal is not None:
            obs[107:109] = fixed_goal
        if task_name == "franka_kitchen":
            for c_task in info.get("episode_task_completions", []):
                kitchen_done.add(c_task)
            trunc = False
        tot_rew += float(rew)

        if task_name in ("humanoid_run", "cheetah_sprint", "walker_biped"):
            torso_xyz = mj_data.xpos[1].ravel()
            cam_main.lookat[0] = float(torso_xyz[0]) + 0.15
            if task_name == "humanoid_run":
                cam_main.lookat[1] = float(torso_xyz[1])
        if orbit_deg != 0.0:
            cam_main.azimuth = base_az + orbit_deg * (step / max(max_steps - 1, 1) - 0.5)

        pip_look = 0.78 * pip_look + 0.22 * _pip_focus_target(task_name, u, mj_data, obs)
        cam_pip.lookat[:] = pip_look

        ok_now = bool(info.get("success", False) or float(info.get("is_success", 0.0)) > 0.5)
        if task_name == "dactyl_tactile":
            ok_now = ok_now or (quat_angle_diff(obs[156:160], obs[163:167]) < 0.12)
        elif task_name == "franka_kitchen":
            ok_now = len(kitchen_done) >= 3
        elif task_name == "ant_maze_nav" and fixed_goal is not None:
            ok_now = ever_ok or (float(np.linalg.norm(obs[105:107] - fixed_goal)) <= 0.65)
        elif task_name in ("humanoid_run", "cheetah_sprint", "walker_biped"):
            ok_now = not term and step > 60
        ever_ok = ever_ok or ok_now

        if step % stride == 0 or term or step == max_steps - 1:
            renderer.update_scene(mj_data, camera=cam_main)
            main_img = renderer.render().copy()
            if clean_plate:
                frames.append(_replace_void_with_obsidian_gradient(main_img))
            else:
                assert pip_renderer is not None
                pip_renderer.update_scene(mj_data, camera=cam_pip)
                pip_img = pip_renderer.render().copy()
                late = step >= int(max_steps * 0.62) or term
                verdict = ""

                if task_name == "franka_kitchen":
                    tags = []
                    if "microwave" in kitchen_done:
                        tags.append("MICRO")
                    if "kettle" in kitchen_done:
                        tags.append("KETTLE")
                    if "slide cabinet" in kitchen_done:
                        tags.append("CABINET")
                    prog = max(0.03, min(1.0, len(kitchen_done) / 3.0))
                    ok_d = len(kitchen_done) == 3
                    joined = "+".join(tags) if tags else "NONE"
                    metric = f"{len(kitchen_done)}/3 APPLIANCES [{joined}]"
                    if ok_d:
                        verdict = "3/3 ALL APPLIANCES SOLVED"
                    elif use_nn and late and len(kitchen_done) == 0:
                        verdict = "STALLED AT STOVE (0/3)"
                elif task_name == "ant_maze_nav" and fixed_goal is not None:
                    gd = float(np.linalg.norm(obs[105:107] - fixed_goal))
                    prog = max(0.03, min(1.0, 1.0 - max(0.0, gd - 0.55) / init_maze_d))
                    ok_d = ever_ok
                    metric = f"DIST TO GOAL: {gd:4.2f} m"
                    if ok_d:
                        verdict = "U-MAZE GOAL LOCKED"
                    elif use_nn and late and gd > 5.0:
                        verdict = "TRAPPED AT DEAD-END WALL"
                elif task_name == "adroit_door":
                    val = float(mj_data.qpos[u.door_hinge_addrs])
                    deg = math.degrees(max(0.0, val))
                    prog = max(0.02, min(1.0, val / 1.35))
                    ok_d = ok_now or val >= 1.35
                    metric = f"DOOR ANGLE: {deg:4.0f} / 77 deg"
                    if ok_d:
                        verdict = f"UNLATCHED & WIDE OPEN ({deg:.0f} deg)"
                    elif use_nn and late and deg < 8.0:
                        verdict = "SLIPPED OFF STIFF LATCH (0 deg)"
                elif task_name == "adroit_hammer":
                    val = float(np.linalg.norm(mj_data.site_xpos[u.target_obj_site_id] - mj_data.site_xpos[u.goal_site_id])) * 1000.0
                    prog = max(0.02, min(1.0, 1.0 - max(0.0, val / 1000.0 - 0.008) / max(init_nail_d - 0.008, 1e-4)))
                    ok_d = ever_ok or val <= 9.8
                    metric = f"NAIL REMAINING: {val:4.1f} mm"
                    if ok_d:
                        verdict = "NAIL DRIVEN FLUSH INTO BOARD"
                    elif use_nn and late and val > 35.0:
                        verdict = f"MISSED HEAVY HAMMER ({val:.0f} mm)"
                elif task_name == "adroit_relocate":
                    val = float(np.linalg.norm(obs[36:39])) * 100.0
                    prog = max(0.02, min(1.0, 1.0 - max(0.0, val - 3.0) / 35.0))
                    ok_d = ever_ok or val <= 4.5
                    metric = f"TARGET ERROR: {val:5.1f} cm"
                    if ok_d:
                        verdict = "SPHERE CAGED IN 3D TARGET"
                    elif use_nn and (val > 80.0 or (late and val > 25.0)):
                        verdict = "DROPPED SPHERE OFF TABLE"
                elif task_name == "dactyl_tactile":
                    ang = quat_angle_diff(obs[156:160], obs[163:167])
                    deg = math.degrees(ang)
                    prog = max(0.02, min(1.0, 1.0 - max(0.0, ang - 0.08) / init_rot))
                    ok_d = ever_ok or deg <= 8.0
                    metric = f"3D POSE ERROR: {deg:5.1f} deg (92-PAD)"
                    if ok_d:
                        verdict = f"TARGET POSE ALIGNED ({deg:.1f} deg)"
                    elif use_nn and late and deg > 45.0:
                        verdict = f"LOST CUBE ORIENTATION ({deg:.0f} deg)"
                else:
                    norm_r = getattr(task, "norm_return", 2000.0)
                    prog = max(0.02, min(1.0, tot_rew / norm_r))
                    dist_x = float(mj_data.xpos[1][0])
                    upside_down = float(mj_data.xmat[1].reshape(3, 3)[2, 2]) < 0.15
                    ok_d = (not term) and not (task_name == "cheetah_sprint" and upside_down)
                    metric = f"DISTANCE: {dist_x:4.1f} m  |  SCORE: {max(0.0, tot_rew):4.0f}"
                    if term:
                        verdict = f"CRASHED TO FLOOR @ {dist_x:.1f} m"
                    elif use_nn and task_name == "cheetah_sprint" and (upside_down or (late and dist_x < 15.0)):
                        verdict = f"FLIPPED UPSIDE-DOWN @ {dist_x:.1f} m"
                    elif not use_nn and late:
                        verdict = f"STABLE SPRINT: {dist_x:.1f} m"

                frames.append(
                    _draw_hud(
                        main_img, pip_img, title, ood_badge, metric, ok_d, prog,
                        is_nn=use_nn, push_active=push_now, verdict_stamp=verdict,
                    )
                )

        if term or trunc:
            toppled = term
            break

    # Let collapsed locomotion ragdoll physically fall onto the floor so the crash is visually unmistakable!
    if toppled and not clean_plate and task_name in ("humanoid_run", "walker_biped"):
        assert pip_renderer is not None
        fskip = getattr(u, "frame_skip", 5)
        dist_x = float(mj_data.xpos[1][0])
        for rg_i in range(24):
            mj_data.ctrl[:] = 0.0
            for _ in range(fskip):
                mujoco.mj_step(mj_model, mj_data)
            if rg_i % stride == 0:
                torso_xyz = mj_data.xpos[1].ravel()
                cam_main.lookat[0] = float(torso_xyz[0]) + 0.15
                pip_look = 0.78 * pip_look + 0.22 * _pip_focus_target(task_name, u, mj_data, obs)
                cam_pip.lookat[:] = pip_look
                renderer.update_scene(mj_data, camera=cam_main)
                pip_renderer.update_scene(mj_data, camera=cam_pip)
                metric = f"DISTANCE: {dist_x:4.1f} m  |  CRASHED"
                frames.append(
                    _draw_hud(
                        renderer.render().copy(), pip_renderer.render().copy(),
                        title, ood_badge, metric, False, 0.05,
                        is_nn=use_nn, push_active=False, verdict_stamp=f"CRASHED TO FLOOR @ {dist_x:.1f} m",
                    )
                )

    if toppled and frames:
        target_len = max_steps // stride
        while len(frames) < target_len:
            frames.append(frames[-1])

    renderer.close()
    if pip_renderer is not None:
        pip_renderer.close()
    env.close()
    return frames


def render_nn_vs_code_duel(
    task_name: str,
    code_sol: str | Path,
    out_path: str | Path,
    seed: int | None = None,
    ood: bool = True,
    width: int = 528,
    height: int = 384,
    stride: int | None = None,
) -> Path:
    """Render synchronized 3D MuJoCo Split-Screen Duel: `Trained PyTorch Neural Net` (Left) vs `Pure Code` (Right)."""
    max_st = 360 if task_name == "franka_kitchen" else getattr(TASK_REGISTRY[task_name], "max_steps", 200)
    eff_stride = stride if stride is not None else max(2, math.ceil(max_st / 140))
    eff_seed = SHOWCASE_SEEDS.get(task_name, 1002) if seed is None else seed
    f_nn = rollout_3d_frames(task_name, use_nn=True, seed=eff_seed, ood=ood, width=width, height=height, stride=eff_stride)
    f_code = rollout_3d_frames(task_name, solution_path=code_sol, use_nn=False, seed=eff_seed, ood=ood, width=width, height=height, stride=eff_stride)
    n = min(max(len(f_nn), len(f_code)), 155)
    sep = np.full((height, 4, 3), (30, 41, 59), dtype=np.uint8)
    merged = [
        np.concatenate([f_nn[min(i, len(f_nn) - 1)], sep, f_code[min(i, len(f_code) - 1)]], axis=1)
        for i in range(n)
    ]
    out_p = Path(out_path)
    if out_p.suffix.lower() == ".gif":
        save_gif(merged, out_p, fps=18)
    else:
        save_mp4(merged, out_p, fps=25)
    return out_p
