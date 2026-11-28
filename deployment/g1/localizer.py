"""Fuse the robot's own odometry (rt/odommodestate, fast, drifts) with ArUco fixes (slow, absolute).

State is the transform world<-odom as a 2D pose. Odometry drives the pose between fixes; each fix
re-estimates world<-odom and we blend towards it, so the pose never jumps hard.
"""
import math
import time

import numpy as np

from .geometry import T_2d, inv, pose2d, wrap


class Localizer:
    def __init__(self, blend: float = 0.3, stale_s: float = 3.0, gate_m: float = 0.5, gate_rad: float = 0.6,
                 gate_reject_max: int = 8):
        self.T_wo = np.eye(4)            # world <- odom
        self.blend = blend
        self.stale_s = stale_s
        self.gate_m, self.gate_rad, self.gate_reject_max = gate_m, gate_rad, gate_reject_max
        self.t_fix = -1e9
        self.n_fix = 0
        self.n_rejected = 0
        self._rejects_in_a_row = 0
        self.have_fix = False
        self.last_innovation = (0.0, 0.0)

    def update_fix(self, world_xyyaw, odom_xyyaw, t: float | None = None) -> bool:
        """Blend a new absolute fix in. Returns False if it was rejected as an outlier.

        Outlier = disagrees with the current world<-odom by more than gate_m / gate_rad. A run of
        gate_reject_max rejections in a row means the estimate itself is wrong (robot was carried,
        odom reset...), then the next fix is accepted hard.
        """
        T_wt = T_2d(*world_xyyaw)
        T_ot = T_2d(*odom_xyyaw)
        T_new = T_wt @ inv(T_ot)
        now = time.time() if t is None else t
        if not self.have_fix:
            self.T_wo = T_new
            self.have_fix = True
        else:
            x0, y0, a0 = pose2d(self.T_wo)
            x1, y1, a1 = pose2d(T_new)
            d, da = math.hypot(x1 - x0, y1 - y0), abs(wrap(a1 - a0))
            self.last_innovation = (d, da)
            if (d > self.gate_m or da > self.gate_rad) and self._rejects_in_a_row < self.gate_reject_max:
                self._rejects_in_a_row += 1
                self.n_rejected += 1
                return False
            b = 1.0 if self._rejects_in_a_row >= self.gate_reject_max else self.blend
            self._rejects_in_a_row = 0
            self.T_wo = T_2d(x0 + b * (x1 - x0), y0 + b * (y1 - y0), a0 + b * wrap(a1 - a0))
        self.t_fix = now
        self.n_fix += 1
        return True

    def world_pose(self, odom_xyyaw):
        return pose2d(self.T_wo @ T_2d(*odom_xyyaw))

    def stale(self, t: float | None = None) -> bool:
        return (time.time() if t is None else t) - self.t_fix > self.stale_s
