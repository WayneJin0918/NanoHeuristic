"""Oracle Heuristic Policy for 30-DoF 3D MuJoCo AdroitHandRelocate-v2."""

import numpy as np

PARAMS = {
    "kp_xy": 2.2,
    "kp_z": 2.4,
    "kp_rx": 2.0,
    "ki_arm": 1.6,
    "kd_arm": 0.10,
    "hover_z": 0.075,
    "grasp_y": -0.025,
    "grasp_z": 0.005,
    "grasp_steps": 14,
    "wr0_hold": 0.25,
    "drop_dist": 0.11,
}

_FLEX = [9, 10, 11, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24]
_ABD = [8, 12, 16, 21]


class Policy:
    def __init__(self):
        self.reset({})

    def reset(self, info: dict):
        self.phase = 0
        self.grasp_t = 0
        self.prev_po = None
        self.prev_ot = None
        self.int_err = np.zeros(3, dtype=np.float64)

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        tx, ty, tz = float(obs[0]), float(obs[1]), float(obs[2])
        rx, ry, rz = float(obs[3]), float(obs[4]), float(obs[5])
        po, ot = obs[30:33], obs[36:39]

        v_po = (po - self.prev_po) * 100.0 if self.prev_po is not None else np.zeros(3)
        v_ot = (ot - self.prev_ot) * 100.0 if self.prev_ot is not None else np.zeros(3)
        self.prev_po = po.copy()
        self.prev_ot = ot.copy()

        hover_off = np.array([0.005, p["grasp_y"], p["hover_z"]])
        grasp_off = np.array([0.005, p["grasp_y"], p["grasp_z"]])

        if self.phase == 0:
            err, vel = hover_off - po, v_po
            if float(np.hypot(err[0], err[1])) < 0.028 and abs(err[2]) < 0.045:
                self.phase, self.int_err[:] = 1, 0.0
        elif self.phase == 1:
            err, vel = grasp_off - po, v_po
            if float(np.linalg.norm(err)) < 0.028:
                self.phase, self.grasp_t, self.int_err[:] = 2, step, 0.0
        elif self.phase == 2:
            err, vel = (grasp_off + np.array([0.0, 0.0, -0.005])) - po, v_po
            if step - self.grasp_t >= int(p["grasp_steps"]):
                self.phase, self.int_err[:] = 3, 0.0
        if self.phase == 3:
            # Servo ball directly to target (-ot = target - obj) with smooth integral gravity trim
            err, vel = -ot, v_ot
            if float(np.linalg.norm(po)) > p["drop_dist"]:
                self.phase, self.int_err[:] = 0, 0.0

        self.int_err = np.clip(self.int_err + err * 0.01, -0.25, 0.25)

        # Exact arm equilibrium u_eq = 0.4*q (gain=500, bias=-200) + 3D Cartesian PD+I
        # Add null-space regularization (ARTy high + gravity trim, ARRx near 0) so redudant Z joints never drift!
        u_tx = 0.4 * tx - p["kp_xy"] * err[0] - p["ki_arm"] * self.int_err[0] + p["kd_arm"] * vel[0]
        u_tz = 0.4 * tz + p["kp_xy"] * err[1] + p["ki_arm"] * self.int_err[1] - p["kd_arm"] * vel[1]
        ty_ns = 0.25 * (0.20 - ty) + 0.08 if self.phase == 3 else 0.0
        u_ty = 0.4 * ty + p["kp_z"] * err[2] + p["ki_arm"] * self.int_err[2] - p["kd_arm"] * vel[2] + ty_ns
        rx_bias = 0.0 if self.phase == 3 else 0.18
        rx_k = 0.45 if self.phase == 3 else 0.15
        u_rx = (
            0.4 * rx
            - p["kp_rx"] * err[2]
            - 0.8 * p["ki_arm"] * self.int_err[2]
            + p["kd_arm"] * vel[2]
            + rx_k * (rx_bias - rx)
        )
        u_ry = 0.4 * ry - 0.4 * ry - (1.4 * err[0] if abs(tx) > 0.18 else 0.0)
        u_rz = 0.4 * rz - 0.5 * rz

        wr0_des = float(np.clip(-rx + (-0.15 if self.phase <= 1 else p["wr0_hold"]), -0.75, 0.55))

        a = np.zeros(30, dtype=np.float64)
        a[0] = u_tx / 0.25
        a[1] = (u_ty - 0.10) / 0.10
        a[2] = (u_tz - 0.10) / 0.40
        a[3] = u_rx / 0.75
        a[4] = u_ry / 0.75
        a[5] = u_rz / 0.75
        a[6] = 0.175 / 0.35
        a[7] = (wr0_des + 0.09) / 0.70

        if self.phase <= 1:
            a[_FLEX] = -1.0
            a[_ABD] = (-0.6, -0.2, 0.2, 0.6)
            a[25:30] = (-0.2, -1.0, 0.0, 0.0, 1.0)
        else:
            a[_FLEX] = 1.0
            a[_ABD] = (0.25, 0.0, 0.0, -0.25)
            a[25:30] = (0.6, 1.0, 0.5, 0.8, -1.0)
        return np.clip(a, -1.0, 1.0)
