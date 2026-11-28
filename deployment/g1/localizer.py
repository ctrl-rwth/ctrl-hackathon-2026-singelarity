"""Fuse the robot's own odometry (rt/odommodestate, fast, drifts) with ArUco fixes (slow, absolute).

State is the transform world<-odom as a 2D pose. Odometry drives the pose between fixes; each fix
re-estimates world<-odom and we blend towards it, so the pose never jumps hard.
"""
import math
import time

import numpy as np

from .geometry import T_2d, inv, pose2d, wrap


class Localizer:
    def __init__(self, blend: float = 0.3, stale_s: float = 3.0):
        self.T_wo = np.eye(4)            # world <- odom
        self.blend = blend
        self.stale_s = stale_s
        self.t_fix = -1e9
        self.n_fix = 0
        self.have_fix = False

    def update_fix(self, world_xyyaw, odom_xyyaw, t: float | None = None):
        T_wt = T_2d(*world_xyyaw)
        T_ot = T_2d(*odom_xyyaw)
        T_new = T_wt @ inv(T_ot)
        if not self.have_fix:
            self.T_wo = T_new
            self.have_fix = True
        else:
            x0, y0, a0 = pose2d(self.T_wo)
            x1, y1, a1 = pose2d(T_new)
            b = self.blend
            self.T_wo = T_2d(x0 + b * (x1 - x0), y0 + b * (y1 - y0), a0 + b * wrap(a1 - a0))
        self.t_fix = time.time() if t is None else t
        self.n_fix += 1

    def world_pose(self, odom_xyyaw):
        return pose2d(self.T_wo @ T_2d(*odom_xyyaw))

    def stale(self, t: float | None = None) -> bool:
        return (time.time() if t is None else t) - self.t_fix > self.stale_s
