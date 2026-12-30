"""Pure-Code Oracle for HalfCheetah-v5: 300ms 6-Phase Hind/Front Bounding Gallop + Hip-Compression Reflex."""
from __future__ import annotations

import math
import numpy as np


class Policy:
    def reset(self, info: dict | None = None) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        z, pitch, rh, rk, rf, fh, fk, _ = (float(v) for v in obs[:8])
        vx, vz, omega, drh, drk, drf, dfh, dfk, dff = (float(v) for v in obs[8:])
        pitch -= 2.0 * math.pi * round(pitch / (2.0 * math.pi))
        spin = omega + 0.074 * (drh + dfh) + 0.043 * (drk + dfk)
        lean = pitch + 0.03 * spin
        h = z + 0.08 + 0.0288 * vz
        rear = max(0.0, -h - 0.516 * lean)
        front = max(0.0, -h + 0.516 * lean)
        slow, fast = 15.0 - vx, min(1.0, max(0.0, (vx - 7.0) / 9.0))
        u = np.zeros(6, dtype=np.float64)
        ph = step % 6
        if ph == 0:
            u[0], u[1] = 3.235 - 0.09454 * drk, 1.731
            u[2] = 0.156 * slow - 8.776 * h - 1.809 * vz - 0.08855 * dfh
            u[3] = -2.216 + 0.2147 * slow - 0.5394 * spin - 2.037 * fh + 1.228 * fk + 1.82 * fast
            u[4], u[5] = -2.601 + 1.741 * fk - 0.1622 * dfk, -0.6791 - 0.4969 * spin
        elif ph == 1:
            u[0] = 1.283 + 14.69 * lean + 3.644 * rh - 0.03625 * drk + 0.141 * dfh
            u[1] = -1.523 + 18.9 * h + 15.72 * lean + 1.442 * vz + 4.697 * rh
            u[2] = -7.678 * lean - 1.289 * vz + 2.953 * rh + 1.917 * fk + 0.07172 * drk - 14.46 * rear
            u[3] = 0.06444 * slow - 0.04291 * dfh + 0.5417 * fast
            u[4] = -0.0371 * slow + 15.92 * h + 5.35 * lean + 2.514 * rh - 0.008464 * drf + 0.08238 * dfh + 0.1204 * dfk - 0.07659 * dff + 15.47 * front + 1.474 * fast
            u[5] = -0.2247 * slow - 0.5563 * vz - 0.05852 * dfh - 0.1526 * dff - 20.72 * front
        elif ph == 2:
            u[0] = -3.189 + 9.55 * h + 0.8561 * fast
            u[1] = -9.662 * h - 1.206 * vz + 1.308 * rh - 0.09982 * drh - 0.07033 * drk
            u[2] = -17.0 * h - 2.641 * spin - 0.2209 * drh
            u[3] = 0.1695 * slow - 19.55 * h - 2.222 * rk - 3.643 * fh - 0.1346 * dfh - 3.281 * fast
            u[4] = 1.565 + 9.01 * h - 0.1015 * dff
            u[5] = -0.08846 * slow + 1.071 * fh + 0.2262 * fk + 0.05974 * drh + 0.06801 * drf
        elif ph == 3:
            u[0] = -0.2133 * slow + 5.325 * lean - 0.09568 * dfh - 0.06141 * dfk
            u[1] = 0.09606 * slow - 18.7 * h - 0.5151 * spin - 0.1266 * drk - 0.03823 * dff
            u[2] = -2.295 + 0.6633 * vz + 0.338 * spin - 0.06714 * dfh + 14.23 * rear
            u[3] = 2.835 - 0.1481 * slow - 9.835 * h + 4.936 * lean - 0.1711 * dfh + 0.03095 * dfk
            u[4] = 1.111 - 0.05404 * slow + 20.81 * h - 11.49 * lean + 0.5741 * spin - 0.08108 * dfk + 32.58 * rear + 20.66 * front
            u[5] = 7.96 * lean + 0.412 * spin + 0.04751 * drh + 0.09868 * dfh + 16.62 * rear - 10.7 * front - 2.956 * fast
        elif ph == 4:
            u[0] = 2.064 + 9.349 * h - 0.4639 * vz
            u[1] = -2.806 + 0.3058 * slow - 18.72 * h + 1.07 * vz - 0.5021 * spin - 0.08624 * dfh + 8.45 * front - 3.579 * fast
            u[2] = -0.1839 * slow + 28.52 * h + 0.4866 * vz + 0.4052 * spin + 1.372 * fh - 0.1937 * drh + 17.07 * rear
            u[3] = 1.142 - 37.01 * h + 17.15 * lean - 5.932 * fh - 0.5855 * fk - 4.124 * rear
            u[4], u[5] = -0.123 * slow - 0.1491 * dfk + 6.299 * rear, 0.06974 - 0.02544 * dfk + 11.7 * rear - 10.58 * front
        else:
            u[0] = 5.484 + 17.47 * lean - 0.8835 * vz + 2.907 * rk - 2.188 * rf - 0.1691 * drh + 0.1445 * drk - 9.288 * rear
            u[1] = -16.05 * h - 6.144 * lean - 1.885 * rk - 1.658 * fh - 0.01697 * drh + 0.09005 * drk - 2.342 * fast
            u[2] = 0.0915 * slow + 24.72 * h + 5.791 * lean - 1.755 * vz - 3.1 * rf
            u[3] = -13.29 * h + 6.436 * lean - 2.809 * fh
            u[4] = -5.084 + 0.1945 * slow + 19.5 * h - 4.108 * lean + 0.6037 * vz - 0.5706 * spin - 0.109 * dfk
            u[5] = -1.793 + 2.075 * h + 0.09102 * drh
        u[0] -= fast * (5.276 * lean - 1.046 * vz)
        u[1] -= 0.2205 * vz * fast
        u[2] += 1.118 * vz * fast
        u[5] += fast * (0.8901 * vz + 0.4213 * spin)
        tilt = pitch + 0.05 * spin
        u[0] += 3.986 * (tilt - max(-0.2, min(0.2, tilt)))
        if z < -0.29 and vx < 1.8:
            p = np.array([-1.0, -1.0, -1.0, 0.4, 0.7, -0.8])
            return p if step % 4 == 0 else -p
        if abs(pitch) > 2.06:
            ang = step * 1.255 - 0.115 * omega + np.array([-0.34, -1.61, 0.37, -1.0, -1.0, -0.62])
            return np.clip(5.0 * np.sin(ang), -1.0, 1.0)
        return np.tanh(u)
