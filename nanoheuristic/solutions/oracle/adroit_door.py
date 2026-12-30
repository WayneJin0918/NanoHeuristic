"""Oracle Heuristic Policy for 28-DoF 3D MuJoCo AdroitHandDoor-v2."""

import math
import numpy as np

PARAMS = {
    "kp_y": 2.3,
    "kp_x": 3.645,
    "kp_z": 2.1,
    "ki_arm": 1.1,
    "kd_arm": 0.08,
    "latch_thr": 1.22,
    "pull_lead": 0.24,
    "pull_ang": 0.067,
    "p2_exit_h": 0.94,
    "push_rad": 0.27,
    "edge_rad": 0.56,
    "p3_fast": 1.35
}

_FINGERS = [7, 8, 9, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22]


class Policy:
    def __init__(self):
        self.reset({})

    def reset(self, info: dict):
        self.phase = 0
        self.prev_palm = None
        self.int_err = np.zeros(3, dtype=np.float64)
        self.h0 = None
        self.prev_h = 0.0
        self.stall = 0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        rx, ry, rz = float(obs[0]), float(obs[1]), float(obs[2])
        latch, hinge = float(obs[27]), float(obs[28])
        palm, handle = obs[29:32], obs[32:35]
        if self.h0 is None:
            self.h0 = handle.copy()

        v_palm = (palm - self.prev_palm) * 100.0 if self.prev_palm is not None else np.zeros(3)
        self.prev_palm = palm.copy()
        vh = (hinge - self.prev_h) * 100.0
        self.prev_h = hinge

        y_rel = 0.50 * math.cos(rx) * math.cos(ry) - 0.05 * math.sin(rx) - 0.70
        tz_est = float(palm[1]) - y_rel
        hx, hy, hz = float(self.h0[0]) + 0.31, float(self.h0[1]) + 0.15, float(self.h0[2])
        edge_x = hx - p["edge_rad"] * math.cos(hinge)
        edge_y = hy - p["edge_rad"] * math.sin(hinge)

        if self.phase == 0:
            tgt = handle + np.array([-0.03, 0.035, 0.055])
            if float(np.linalg.norm(palm - tgt)) < 0.05:
                self.phase, self.int_err[:], self.stall = 1, 0.0, 0
        elif self.phase == 1:
            tgt = handle + np.array([-0.035, 0.045, -0.065])
            if latch >= p["latch_thr"] or hinge >= 0.15:
                self.phase, self.int_err[:], self.stall = 2, 0.0, 0
        elif self.phase == 2:
            ang = hinge + p["pull_ang"]
            lead = 0.19 if hinge < 0.65 else p["pull_lead"]
            pz = -0.015 if hinge < 0.18 else 0.025
            tgt = handle + np.array([-0.01 + lead * math.sin(ang), -lead * math.cos(ang), pz])
            self.stall = self.stall + 1 if vh < 0.25 else 0
            if hinge < 0.15 and latch < 1.14:
                self.phase, self.int_err[:] = 1, 0.0
            elif hinge < 0.65 and float(np.linalg.norm(palm - handle)) > 0.24:
                self.phase, self.int_err[:] = 0, 0.0
            elif (hinge >= p["p2_exit_h"] and (vh < 0.9 or hinge >= 1.04)) or (hinge >= 0.58 and self.stall > 18):
                self.phase, self.int_err[:] = 3, 0.0
        elif self.phase == 3:
            tgt = np.array([max(float(palm[0]), 0.33), -0.31, hz + 0.08])
            if palm[1] < -0.24 and palm[2] > hz:
                self.phase, self.int_err[:] = 4, 0.0
        elif self.phase == 4:
            tgt = np.array([edge_x - 0.09, min(edge_y - 0.11, -0.25), hz + 0.06])
            if palm[0] < edge_x - 0.04:
                self.phase, self.int_err[:] = 5, 0.0
        elif self.phase == 5:
            tgt = np.array([edge_x - 0.08, edge_y + 0.10, hz + 0.05])
            if palm[1] > edge_y + 0.01:
                self.phase, self.int_err[:] = 6, 0.0
            elif hinge < 0.28:
                self.phase, self.int_err[:] = 0, 0.0
        if self.phase == 6:
            pt_x = hx - p["push_rad"] * math.cos(hinge)
            pt_y = hy - p["push_rad"] * math.sin(hinge)
            tgt = np.array([pt_x + 0.32 * math.sin(hinge), pt_y - 0.32 * math.cos(hinge), hz + 0.04])
            if hinge < 0.28:
                self.phase, self.int_err[:] = 0, 0.0

        err = tgt - palm
        self.int_err = np.clip(self.int_err + err * 0.01, -0.35, 0.35)
        gs = p["p3_fast"] if self.phase >= 3 else 1.0
        u_tz = 0.4 * tz_est + gs * p["kp_y"] * err[1] + p["ki_arm"] * self.int_err[1] - p["kd_arm"] * v_palm[1]
        u_rx = 0.4 * rx - gs * p["kp_z"] * err[2] - p["ki_arm"] * self.int_err[2] + (p["kd_arm"] + 0.02) * v_palm[2]
        u_ry = 0.4 * ry - gs * p["kp_x"] * err[0] - p["ki_arm"] * self.int_err[0] + (p["kd_arm"] + 0.02) * v_palm[0]

        if self.phase == 0:
            rz_des, wr1_des, wr0_des = 0.0, 0.0, -0.10
        elif self.phase == 1:
            rz_des, wr1_des, wr0_des = min(1.6, latch + 0.40), 0.0, 0.25
        elif self.phase == 2:
            rz_des = min(1.4, latch + 0.20) if hinge < 0.5 else max(0.3, 1.3 - 0.8 * (hinge - 0.5))
            wr1_des, wr0_des = (-0.15 if hinge < 0.5 else -0.52), (0.45 if hinge < 0.8 else 0.20)
        elif self.phase in (3, 4, 5):
            rz_des, wr1_des, wr0_des = 0.0, 0.0, 0.25
        else:
            rz_des, wr1_des, wr0_des = 0.0, -0.52, -0.05
            u_ry = min(u_ry, -0.75)

        a = np.zeros(28, dtype=np.float64)
        a[0] = (u_tz - 0.1) / 0.4
        a[1] = u_rx / 0.75
        a[2] = u_ry / 0.75
        a[3] = (0.4 * rz + 0.6 * (rz_des - rz) - 0.5) / 1.5
        a[4] = (wr1_des + 0.175) / 0.35
        a[5] = (wr0_des + 0.09) / 0.7
        if self.phase in (0, 6):
            a[_FINGERS] = -1.0
            a[23:28] = (-0.3, -1.0, 0.0, 0.0, 1.0)
        else:
            a[_FINGERS] = 1.0
            a[23:28] = (0.6, 1.0, 0.5, 0.8, -1.0)
        return np.clip(a, -1.0, 1.0)
