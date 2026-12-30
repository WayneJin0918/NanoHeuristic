"""Small-Model Harness (~48 SLOC, verified 3D arm PID + latch-pull-push arc + AutoTuner) for adroit_door."""

import math
import numpy as np

from nanoheuristic.primitives import adroit_door_arm_servo, adroit_forearm_tz_est, shadowhand_tendon_synergy

PARAMS = {
    "kp_y": 2.3,
    "kp_x": 2.34,
    "kp_z": 1.3650000000000002,
    "latch_thr": 1.22,
    "pull_lead": 0.24
}


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.phase = 0
        self.prev_palm = None
        self.h0 = None
        self.int_e = np.zeros(3, dtype=np.float64)

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        rx, ry, rz = float(obs[0]), float(obs[1]), float(obs[2])
        latch, hinge, palm, handle = float(obs[27]), float(obs[28]), obs[29:32], obs[32:35]
        if self.h0 is None:
            self.h0 = handle.copy()
        vp = (palm - self.prev_palm) * 100.0 if self.prev_palm is not None else np.zeros(3)
        self.prev_palm = palm.copy()
        tz = adroit_forearm_tz_est(float(palm[1]), rx, ry)
        hx, hy, hz = float(self.h0[0]) + 0.31, float(self.h0[1]) + 0.15, float(self.h0[2])
        ex, ey = hx - 0.56 * math.cos(hinge), hy - 0.56 * math.sin(hinge)

        if self.phase == 0:
            tgt = handle + np.array([-0.03, 0.035, 0.055])
            if float(np.linalg.norm(palm - tgt)) < 0.05:
                self.phase, self.int_e[:] = 1, 0.0
        elif self.phase == 1:
            tgt = handle + np.array([-0.035, 0.045, -0.065])
            if latch >= p["latch_thr"] or hinge >= 0.15:
                self.phase, self.int_e[:] = 2, 0.0
        elif self.phase == 2:
            ang = hinge + 0.07
            tgt = handle + np.array([p["pull_lead"] * math.sin(ang), -p["pull_lead"] * math.cos(ang), 0.02])
            if hinge >= 0.94:
                self.phase, self.int_e[:] = 3, 0.0
        elif self.phase == 3:
            tgt = np.array([max(float(palm[0]), 0.33), -0.31, hz + 0.08])
            if palm[1] < -0.24:
                self.phase, self.int_e[:] = 4, 0.0
        elif self.phase == 4:
            tgt = np.array([ex - 0.09, min(ey - 0.11, -0.25), hz + 0.06])
            if palm[0] < ex - 0.04:
                self.phase, self.int_e[:] = 5, 0.0
        if self.phase >= 5:
            tgt = np.array([hx - 0.27 * math.cos(hinge) + 0.32 * math.sin(hinge), hy - 0.27 * math.sin(hinge) - 0.32 * math.cos(hinge), hz + 0.04])

        err = tgt - palm
        self.int_e = np.clip(self.int_e + err * 0.01, -0.35, 0.35)
        rz_d = min(1.5, latch + 0.30) if self.phase in (1, 2) else 0.0
        wr1_d = -0.52 if (self.phase >= 5 or (self.phase == 2 and hinge > 0.5)) else 0.0
        wr0_d = -0.08 if self.phase in (0, 5) else 0.28
        a = np.zeros(28, dtype=np.float64)
        a[:6] = adroit_door_arm_servo(
            rx, ry, rz, tz, err, self.int_e, vp, rz_d, wr1_d, wr0_d,
            kp_y=p["kp_y"], kp_x=p["kp_x"], kp_z=p["kp_z"],
            gain_scale=(1.35 if self.phase >= 3 else 1.0), push_mode=(self.phase >= 5),
        )
        a[6:28] = shadowhand_tendon_synergy(close=(self.phase in (1, 2)))
        return a
