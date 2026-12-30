"""Small-Model Harness (~42 SLOC, verified 3D arm PID + eigengrasp primitives + AutoTuner) for adroit_relocate."""

import numpy as np

from nanoheuristic.primitives import adroit_relocate_arm_servo, shadowhand_tendon_synergy

PARAMS = {"kp_xy": 2.2, "kp_z": 2.4, "ki": 1.6, "kd": 0.10, "hover_z": 0.075}


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.phase = 0
        self.t_close = 0
        self.prev_po = None
        self.prev_ot = None
        self.int_e = np.zeros(3, dtype=np.float64)

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        po, ot = obs[30:33], obs[36:39]
        v_po = (po - self.prev_po) * 100.0 if self.prev_po is not None else np.zeros(3)
        v_ot = (ot - self.prev_ot) * 100.0 if self.prev_ot is not None else np.zeros(3)
        self.prev_po, self.prev_ot = po.copy(), ot.copy()

        if self.phase == 0:
            err, vel = np.array([0.005, -0.025, p["hover_z"]]) - po, v_po
            if float(np.hypot(err[0], err[1])) < 0.028 and abs(float(err[2])) < 0.045:
                self.phase, self.int_e[:] = 1, 0.0
        elif self.phase == 1:
            err, vel = np.array([0.005, -0.025, 0.005]) - po, v_po
            if float(np.linalg.norm(err)) < 0.028:
                self.phase, self.t_close, self.int_e[:] = 2, step, 0.0
        elif self.phase == 2:
            err, vel = np.array([0.005, -0.025, 0.0]) - po, v_po
            if step - self.t_close >= 14:
                self.phase, self.int_e[:] = 3, 0.0
        if self.phase == 3:
            err, vel = -ot, v_ot
            if float(np.linalg.norm(po)) > 0.11:
                self.phase, self.int_e[:] = 0, 0.0

        self.int_e = np.clip(self.int_e + err * 0.01, -0.25, 0.25)
        a = np.zeros(30, dtype=np.float64)
        a[:8] = adroit_relocate_arm_servo(
            obs[:6], err, self.int_e, vel, carry=(self.phase == 3),
            kp_xy=p["kp_xy"], kp_z=p["kp_z"], ki=p["ki"], kd=p["kd"],
        )
        a[8:30] = shadowhand_tendon_synergy(close=(self.phase >= 2), spread=(0.60 if self.phase <= 1 else 0.25))
        return a
