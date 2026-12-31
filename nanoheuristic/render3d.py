"""Minimalist Studio-Grade 3D MuJoCo GPU-EGL Duel Renderer (`Neural Policy` vs `Heuristic Code`).

Designed with an Apple Keynote / modern research launch film aesthetic:
- Pure neutral titanium-obsidian studio surfaces (#060607 -> #0E0E11) with zero neon color clutter
- Unobstructed full-bleed 3D framing (no distracting PiP inset boxes)
- Frosted-glass micro-capsules with variable-weight proportional grotesque typography (`HankenGrotesk`)
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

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
_FONT_REG = _REPO_ROOT / "assets" / "fonts" / "Roboto-Regular.ttf"
_FONT_MED = _REPO_ROOT / "assets" / "fonts" / "Roboto-Medium.ttf"
_FONT_BOLD = _REPO_ROOT / "assets" / "fonts" / "Roboto-Bold.ttf"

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

OOD_CONTEXT: dict[str, str] = {
    "franka_kitchen": "2.5x Stiff Hinges",
    "ant_maze_nav": "Cross-Wall U-Maze",
    "humanoid_run": "25N Lateral Impulse",
    "cheetah_sprint": "+32% Payload · Low Friction",
    "walker_biped": "+32% Payload · Low Friction",
    "adroit_door": "2.2x Stiff Latch",
    "adroit_hammer": "1.4x Heavy Hammer",
    "adroit_relocate": "Heavy Low-Friction Sphere",
    "dactyl_tactile": "92-Sensor In-Hand Rotation",
}

_CAM_PRESETS: dict[str, dict[str, Any]] = {
    "franka_kitchen": {"lookat": (-0.22, 0.48, 2.06), "distance": 1.94, "azimuth": 128.0, "elevation": -19.0},
    "ant_maze_nav": {"lookat": (0.0, -0.25, 0.40), "distance": 14.8, "azimuth": 90.0, "elevation": -58.0},
    "humanoid_run": {"lookat": (0.0, 0.0, 1.00), "distance": 3.10, "azimuth": 122.0, "elevation": -15.0},
    "cheetah_sprint": {"lookat": (0.0, 0.0, 0.45), "distance": 2.82, "azimuth": 90.0, "elevation": -14.0},
    "walker_biped": {"lookat": (0.0, 0.0, 0.88), "distance": 3.00, "azimuth": 90.0, "elevation": -14.0},
    "adroit_door": {"lookat": (-0.04, -0.16, 0.30), "distance": 0.92, "azimuth": 134.0, "elevation": -23.0},
    "adroit_hammer": {"lookat": (-0.04, -0.12, 0.17), "distance": 0.76, "azimuth": 138.0, "elevation": -25.0},
    "adroit_relocate": {"lookat": (0.00, -0.04, 0.23), "distance": 0.93, "azimuth": 135.0, "elevation": -26.0},
    "dactyl_tactile": {"lookat": (1.00, 0.86, 0.17), "distance": 0.43, "azimuth": 140.0, "elevation": -29.0},
}


def _sans(size: int, weight: int = 540) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fp = _FONT_BOLD if weight >= 640 else (_FONT_MED if weight >= 500 else _FONT_REG)
    if not fp.exists():
        return ImageFont.load_default()
    return ImageFont.truetype(str(fp), size=size)


def _apply_studio_visuals(model: Any, task_name: str) -> None:
    """Apply calm, neutral titanium-charcoal studio materials (zero harsh glare, zero saturated blue tint)."""
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 800)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), 600)
    model.vis.headlight.ambient[:] = (0.30, 0.30, 0.32)
    model.vis.headlight.diffuse[:] = (0.74, 0.74, 0.76)
    model.vis.headlight.specular[:] = (0.36, 0.36, 0.38)

    if task_name == "dactyl_tactile":
        for gid in range(model.ngeom):
            rgba = model.geom_rgba[gid]
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE or (rgba[1] > 0.70 and rgba[1] > rgba[0] + 0.15):
                model.geom_rgba[gid] = (0.07, 0.07, 0.08, 1.0)
    elif task_name == "ant_maze_nav":
        for gid in range(model.ngeom):
            nm = model.geom(gid).name or ""
            if "block" in nm:
                model.geom_rgba[gid] = (0.15, 0.15, 0.17, 1.0)
            elif model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
                model.geom_rgba[gid] = (0.07, 0.07, 0.08, 1.0)
            elif "target" in nm:
                model.geom_rgba[gid] = (0.43, 0.90, 0.73, 1.0)
        for sid in range(model.nsite):
            if "target" in (model.site(sid).name or ""):
                model.site_rgba[sid] = (0.43, 0.90, 0.73, 0.92)
    elif task_name == "franka_kitchen":
        for mid in range(model.nmat):
            mname = (model.mat(mid).name or "").lower()
            if "panda" not in mname and "white" not in mname:
                model.mat_texid[mid] = -1
            if any(k in mname for k in ("counter", "marble", "wall", "floor", "wood", "cab")):
                model.mat_texid[mid] = -1
                model.mat_rgba[mid] = (0.15, 0.15, 0.17, 1.0)
        for gid in range(model.ngeom):
            bname = (model.body(model.geom_bodyid[gid]).name or "").lower()
            gname = (model.geom(gid).name or "").lower()
            if any(k in bname for k in ("panda", "hand", "finger", "link")):
                continue
            if "kettle" in bname or "kettle" in gname:
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = (0.72, 0.78, 0.84, 1.0)
            elif "micro" in bname or "micro" in gname:
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = (0.32, 0.30, 0.29, 1.0)
            elif "slide" in bname or "hinge" in bname:
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = (0.24, 0.26, 0.29, 1.0)
            else:
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = (0.08, 0.08, 0.09, 1.0) if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE else (0.13, 0.13, 0.15, 1.0)
    elif task_name in ("adroit_door", "adroit_hammer", "adroit_relocate"):
        for mid in range(model.nmat):
            mname = (model.mat(mid).name or "").lower()
            if any(k in mname for k in ("table", "ground", "floor", "marble")):
                model.mat_texid[mid] = -1
                model.mat_rgba[mid] = (0.09, 0.09, 0.105, 1.0)
        for gid in range(model.ngeom):
            bname = (model.body(model.geom_bodyid[gid]).name or "").lower()
            gname = (model.geom(gid).name or "").lower()
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE or "table" in bname or "table" in gname:
                model.geom_matid[gid] = -1
                model.geom_rgba[gid] = (0.09, 0.09, 0.105, 1.0)
            elif task_name == "adroit_relocate" and ("object" in bname or "obj" in gname):
                model.geom_rgba[gid] = (0.82, 0.86, 0.90, 1.0)
        if task_name == "adroit_relocate":
            for sid in range(model.nsite):
                if "target" in (model.site(sid).name or "").lower():
                    model.site_rgba[sid] = (0.43, 0.90, 0.73, 0.44)
    elif task_name in ("humanoid_run", "cheetah_sprint", "walker_biped"):
        for mid in range(model.nmat):
            model.mat_reflectance[mid] = min(float(model.mat_reflectance[mid]), 0.06)
        if task_name != "cheetah_sprint":
            for gid in range(model.ngeom):
                if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
                    model.geom_rgba[gid] = (0.46, 0.46, 0.49, 1.0)


def _replace_void_with_obsidian_gradient(rgb: np.ndarray) -> np.ndarray:
    void = ((rgb[:, :, 0] <= 4) & (rgb[:, :, 1] <= 4) & (rgb[:, :, 2] <= 6)) | (
        (rgb[:, :, 1] >= 180) & (rgb[:, :, 1].astype(np.int16) - rgb[:, :, 0].astype(np.int16) >= 45)
    )
    if not np.any(void):
        return rgb
    h, w, _ = rgb.shape
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    v = np.uint8(6 + 9 * t)
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = v
    bg[:, :, 1] = v
    bg[:, :, 2] = np.uint8(7 + 10 * t)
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


def _draw_minimalist_hud(
    frame_np: np.ndarray,
    role_primary: str,
    role_secondary: str,
    right_context: str,
    metric_primary: str,
    metric_status: str,
    ok: bool,
    prog: float,
    is_nn: bool = False,
    failed: bool = False,
    impulse_now: bool = False,
) -> np.ndarray:
    """Render an Apple-Keynote-style frosted glass minimalist HUD at 2x supersampled typography."""
    clean = _replace_void_with_obsidian_gradient(frame_np)
    base = Image.fromarray(clean).convert("RGBA")
    w, h = base.size

    # Soft top & bottom neutral vignettes so floating proportional type reads effortlessly
    vig = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vig)
    for yy in range(54):
        vd.line([(0, yy), (w, yy)], fill=(4, 4, 5, int(135 * (1.0 - yy / 54.0))))
    for yy in range(h - 56, h):
        vd.line([(0, yy), (w, yy)], fill=(4, 4, 5, int(165 * ((yy - (h - 56)) / 56.0))))
    base = Image.alpha_composite(base, vig)

    # Render HUD overlay at 2x supersampling for razor-sharp proportional kerning and anti-aliased circles
    S = 2
    W2, H2 = w * S, h * S
    ov = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    f_role_b = _sans(13 * S, 700)
    f_role_m = _sans(13 * S, 500)
    f_ctx = _sans(12 * S, 500)
    f_met_b = _sans(14 * S, 700)
    f_met_m = _sans(13 * S, 500)

    # Top-left frosted capsule (neutral dark glass + 1px 10%-white specular rim, NO neon borders)
    bb1 = od.textbbox((0, 0), role_primary, font=f_role_b)
    bb2 = od.textbbox((0, 0), role_secondary, font=f_role_m)
    w1, h1 = bb1[2] - bb1[0], bb1[3] - bb1[1]
    w2 = bb2[2] - bb2[0]
    px, py = 14 * S, 13 * S
    pill_w = 25 * S + w1 + w2 + 14 * S
    pill_h = 28 * S

    # Frosted blur behind capsule
    crop_box = (px // S, py // S, min(w, (px + pill_w) // S + 2), min(h, (py + pill_h) // S + 2))
    blurred = base.crop(crop_box).filter(ImageFilter.GaussianBlur(radius=6))
    mask_b = Image.new("L", blurred.size, 0)
    ImageDraw.Draw(mask_b).rounded_rectangle([0, 0, blurred.width - 1, blurred.height - 1], radius=13, fill=255)
    base.paste(blurred, (crop_box[0], crop_box[1]), mask_b)

    od.rounded_rectangle(
        [px, py, px + pill_w, py + pill_h],
        radius=13 * S,
        fill=(18, 18, 21, 182),
        outline=(255, 255, 255, 28),
        width=max(1, S // 2 + 1),
    )

    # Subtle 5px status dot
    dot_col = (
        (217, 107, 112, 245) if (is_nn and failed)
        else ((113, 113, 122, 235) if is_nn else (110, 231, 183, 245))
    )
    dcx, dcy, dr = px + 13 * S, py + pill_h // 2, 3 * S + 1
    od.ellipse([dcx - dr, dcy - dr, dcx + dr, dcy + dr], fill=dot_col)

    ty = py + (pill_h - h1) // 2 - bb1[1]
    od.text((px + 23 * S, ty), role_primary, fill=(245, 245, 247, 252), font=f_role_b)
    od.text((px + 23 * S + w1, ty), role_secondary, fill=(184, 184, 192, 248), font=f_role_m)

    # Top-right quiet context text (or transient impulse tag)
    ctx_txt = "25N Impulse Active" if impulse_now else right_context
    ctx_col = (238, 158, 162, 250) if impulse_now else (190, 190, 198, 238)
    if ctx_txt:
        bbc = od.textbbox((0, 0), ctx_txt, font=f_ctx)
        cw = bbc[2] - bbc[0]
        od.text((W2 - cw - 16 * S, py + 7 * S - bbc[1]), ctx_txt, fill=ctx_col, font=f_ctx)

    # Bottom-left two-tone proportional telemetry (pure floating type over dark vignette, Apple Keynote style)
    by = H2 - 31 * S
    bbm1 = od.textbbox((0, 0), metric_primary, font=f_met_b)
    mw1 = bbm1[2] - bbm1[0]
    od.text((16 * S, by - bbm1[1]), metric_primary, fill=(245, 245, 247, 248), font=f_met_b)

    if metric_status:
        st_col = (
            (217, 107, 112, 240) if (is_nn and failed)
            else ((134, 239, 198, 245) if (not is_nn and ok) else (142, 142, 147, 235))
        )
        bbm2 = od.textbbox((0, 0), metric_status, font=f_met_m)
        od.text((16 * S + mw1 + 8 * S, by + 1 * S - bbm2[1]), metric_status, fill=st_col, font=f_met_m)

    # Bottom 2px razor hairline progress bar
    p_clamp = max(0.02, min(1.0, prog))
    od.rectangle([0, H2 - 3 * S, W2, H2], fill=(255, 255, 255, 20))
    bar_col = (82, 82, 91, 220) if is_nn else (167, 243, 208, 235)
    od.rectangle([0, H2 - 3 * S, int(W2 * p_clamp), H2], fill=bar_col)

    ov_sm = ov.resize((w, h), Image.Resampling.LANCZOS)
    return np.asarray(Image.alpha_composite(base, ov_sm).convert("RGB"))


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
                "-crf", "18", "-preset", "fast", "-movflags", "+faststart", str(out_p),
            ],
            check=True,
        )


def save_gif(frames: list[np.ndarray], out_path: str | Path, fps: int = 18, max_width: int = 960) -> None:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h0, w0 = frames[0].shape[:2]
    scale_flt = f"scale={max_width}:-2:flags=lanczos," if w0 > max_width else ""
    with tempfile.TemporaryDirectory() as td:
        for idx, fr in enumerate(frames):
            Image.fromarray(fr).save(f"{td}/f_{idx:04d}.png")
        pal = f"{td}/palette.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                "-i", f"{td}/f_%04d.png",
                "-vf", f"{scale_flt}palettegen=max_colors=256:stats_mode=full",
                pal,
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                "-i", f"{td}/f_%04d.png", "-i", pal,
                "-lavfi", f"{scale_flt}paletteuse=dither=bayer:bayer_scale=5",
                str(out_p),
            ],
            check=True,
        )


def rollout_3d_frames(
    task_name: str,
    solution_path: str | Path | None = None,
    use_nn: bool = False,
    label: str = "",
    seed: int | None = None,
    ood: bool = True,
    width: int = 560,
    height: int = 384,
    stride: int = 2,
    clean_plate: bool = False,
    orbit_deg: float = 0.0,
) -> list[np.ndarray]:
    """Simulate & render a 3D MuJoCo episode using either Pure Heuristic Code or the Trained Neural Policy."""
    task = TASK_REGISTRY[task_name]
    env_id = getattr(task, "env_id")
    max_steps = 360 if (task_name == "franka_kitchen" and not clean_plate) else getattr(task, "max_steps", 200)
    act_lim = getattr(task, "act_limit", 1.0)
    eff_seed = SHOWCASE_SEEDS.get(task_name, 1002) if seed is None else seed
    nn_rec = get_nn_opponent(task_name)

    if use_nn:
        policy = make_robotics_nn_policy(task_name)
        role_p = label or "Neural Policy"
        role_s = "" if label else f" · {nn_rec['params']//1000}K"
        right_ctx = OOD_CONTEXT.get(task_name, "") if ood else ""
    else:
        assert solution_path is not None
        src_bytes = len(Path(solution_path).read_bytes())
        comp_x = max(1, int(round(nn_rec["weight_bytes"] / max(src_bytes, 1))))
        mod = load_solution_module(solution_path)
        policy_cls, err = task.get_policy_cls(mod)
        if err or policy_cls is None:
            raise RuntimeError(err.error if err else "Missing Policy")
        policy = policy_cls()
        role_p = label or "Heuristic Code"
        role_s = "" if label else f" · {src_bytes/1024:.1f} KB"
        right_ctx = f"{comp_x}x Smaller"

    env, obs, meta = make_robotics_env(task_name, env_id, ood=ood, seed=eff_seed)
    u = env.unwrapped
    mj_model, mj_data = get_mj_model_data(env)
    _apply_studio_visuals(mj_model, task_name)
    if hasattr(policy, "reset"):
        policy.reset({"nu": mj_model.nu, "max_steps": max_steps})

    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    cam_main = _make_mj_camera(_CAM_PRESETS[task_name])
    base_az = _CAM_PRESETS[task_name]["azimuth"]

    init_nail_d = float(np.linalg.norm(mj_data.site_xpos[u.target_obj_site_id] - mj_data.site_xpos[u.goal_site_id])) if task_name == "adroit_hammer" else 0.09
    init_rot = max(0.25, quat_angle_diff(obs[156:160], obs[163:167])) if task_name == "dactyl_tactile" else 1.0
    fixed_goal = obs[107:109].copy() if task_name == "ant_maze_nav" else None
    init_maze_d = max(1.5, float(np.linalg.norm(obs[105:107] - fixed_goal))) if fixed_goal is not None else 1.0
    kitchen_done: set[str] = set()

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
                late = step >= int(max_steps * 0.60) or term
                failed = False

                if task_name == "franka_kitchen":
                    n_k = len(kitchen_done)
                    prog = max(0.02, min(1.0, n_k / 3.0))
                    ok_d = n_k == 3
                    failed = use_nn and late and n_k == 0
                    m_pri = f"{n_k} of 3 Appliances"
                    m_st = "· Completed" if ok_d else ("· Stalled" if failed else "· In Progress")
                elif task_name == "ant_maze_nav" and fixed_goal is not None:
                    gd = float(np.linalg.norm(obs[105:107] - fixed_goal))
                    prog = max(0.02, min(1.0, 1.0 - max(0.0, gd - 0.55) / init_maze_d))
                    ok_d = ever_ok
                    failed = use_nn and late and gd > 5.0
                    m_pri = f"{gd:4.1f} m to Goal"
                    m_st = "· Reached" if ok_d else ("· Blocked by Wall" if failed else "")
                elif task_name == "adroit_door":
                    val = float(mj_data.qpos[u.door_hinge_addrs])
                    deg = math.degrees(max(0.0, val))
                    prog = max(0.02, min(1.0, val / 1.35))
                    ok_d = ok_now or val >= 1.35
                    failed = use_nn and late and deg < 8.0
                    m_pri = f"{deg:.0f} deg Hinge"
                    m_st = "· Unlatched" if ok_d else ("· Latch Slipped" if failed else "")
                elif task_name == "adroit_hammer":
                    val = float(np.linalg.norm(mj_data.site_xpos[u.target_obj_site_id] - mj_data.site_xpos[u.goal_site_id])) * 1000.0
                    prog = max(0.02, min(1.0, 1.0 - max(0.0, val / 1000.0 - 0.008) / max(init_nail_d - 0.008, 1e-4)))
                    ok_d = ever_ok or val <= 9.8
                    failed = use_nn and late and val > 35.0
                    m_pri = f"{val:.1f} mm Nail Gap"
                    m_st = "· Driven Flush" if ok_d else ("· Missed Strike" if failed else "")
                elif task_name == "adroit_relocate":
                    val = float(np.linalg.norm(obs[36:39])) * 100.0
                    prog = max(0.02, min(1.0, 1.0 - max(0.0, val - 3.0) / 35.0))
                    ok_d = ever_ok or val <= 4.5
                    failed = use_nn and (val > 80.0 or (late and val > 25.0))
                    m_pri = "Off Table" if val > 95.0 else f"{val:.1f} cm Error"
                    m_st = "· Target Locked" if ok_d else ("· Sphere Dropped" if failed else "")
                elif task_name == "dactyl_tactile":
                    ang = quat_angle_diff(obs[156:160], obs[163:167])
                    deg = math.degrees(ang)
                    prog = max(0.02, min(1.0, 1.0 - max(0.0, ang - 0.08) / init_rot))
                    ok_d = ever_ok or deg <= 8.0
                    failed = use_nn and late and deg > 45.0
                    m_pri = f"{deg:.1f} deg Pose Error"
                    m_st = "· Aligned" if ok_d else ("· Unaligned" if failed else "")
                else:
                    norm_r = getattr(task, "norm_return", 2000.0)
                    prog = max(0.02, min(1.0, tot_rew / norm_r))
                    dist_x = float(mj_data.xpos[1][0])
                    upside_down = float(mj_data.xmat[1].reshape(3, 3)[2, 2]) < 0.15
                    failed = term or (task_name == "cheetah_sprint" and upside_down)
                    ok_d = (not failed) and late
                    m_pri = f"{dist_x:4.1f} m"
                    if term:
                        m_st = "· Toppled"
                    elif task_name == "cheetah_sprint" and upside_down:
                        m_st = "· Inverted"
                    elif not use_nn and late:
                        m_st = "· Stable Stride"
                    else:
                        m_st = ""

                frames.append(
                    _draw_minimalist_hud(
                        main_img, role_p, role_s, right_ctx, m_pri, m_st,
                        ok=ok_d, prog=prog, is_nn=use_nn, failed=failed, impulse_now=push_now,
                    )
                )

        if term or trunc:
            toppled = term
            break

    # Natural passive gravity settle after termination so locomotion collapse reads effortlessly
    if toppled and not clean_plate and task_name in ("humanoid_run", "walker_biped"):
        fskip = getattr(u, "frame_skip", 5)
        dist_x = float(mj_data.xpos[1][0])
        for rg_i in range(24):
            mj_data.ctrl[:] = 0.0
            for _ in range(fskip):
                mujoco.mj_step(mj_model, mj_data)
            if rg_i % stride == 0:
                torso_xyz = mj_data.xpos[1].ravel()
                cam_main.lookat[0] = float(torso_xyz[0]) + 0.15
                renderer.update_scene(mj_data, camera=cam_main)
                frames.append(
                    _draw_minimalist_hud(
                        renderer.render().copy(), role_p, role_s, right_ctx,
                        f"{dist_x:4.1f} m", "· Toppled",
                        ok=False, prog=0.04, is_nn=use_nn, failed=True, impulse_now=False,
                    )
                )

    if toppled and frames:
        target_len = max_steps // stride
        while len(frames) < target_len:
            frames.append(frames[-1])

    renderer.close()
    env.close()
    return frames


def render_nn_vs_code_duel(
    task_name: str,
    code_sol: str | Path,
    out_path: str | Path,
    seed: int | None = None,
    ood: bool = True,
    width: int = 560,
    height: int = 384,
    stride: int | None = None,
) -> Path:
    """Render synchronized 3D MuJoCo Split-Screen Duel: `Neural Policy` (Left) vs `Heuristic Code` (Right)."""
    max_st = 360 if task_name == "franka_kitchen" else getattr(TASK_REGISTRY[task_name], "max_steps", 200)
    eff_stride = stride if stride is not None else max(2, math.ceil(max_st / 140))
    eff_seed = SHOWCASE_SEEDS.get(task_name, 1002) if seed is None else seed
    f_nn = rollout_3d_frames(task_name, use_nn=True, seed=eff_seed, ood=ood, width=width, height=height, stride=eff_stride)
    f_code = rollout_3d_frames(task_name, solution_path=code_sol, use_nn=False, seed=eff_seed, ood=ood, width=width, height=height, stride=eff_stride)
    n = min(max(len(f_nn), len(f_code)), 155)
    # 1px neutral titanium hairline divider
    sep = np.full((height, 2, 3), (38, 38, 42), dtype=np.uint8)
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
