"""Walk to a goal pose in the tag/world frame. Needs --tags and --goal; stops when no fresh fix."""
import math

from g1.geometry import wrap
from g1.types import Action, Obs


class WalkToPolicy:
    name = "walk_to"
    k_pos, k_yaw = 0.6, 1.0
    tol_pos, tol_yaw = 0.10, math.radians(8)
    face_first_beyond = 0.4      # further than this: turn towards the goal before walking

    def __init__(self, goal=(0.0, 0.0, 0.0)):
        self.goal = goal
        self.done = False

    def reset(self, obs: Obs):
        self.done = False

    def act(self, obs: Obs) -> Action:
        info = {"policy": self.name}
        if obs.world_xyyaw is None or not obs.fix_fresh:
            info["state"] = "no fix"
            return Action(vel=(0.0, 0.0, 0.0), info=info)
        x, y, yaw = obs.world_xyyaw
        gx, gy, gyaw = self.goal
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        # goal offset in body frame
        bx = math.cos(yaw) * dx + math.sin(yaw) * dy
        by = -math.sin(yaw) * dx + math.cos(yaw) * dy
        if dist < self.tol_pos and abs(wrap(gyaw - yaw)) < self.tol_yaw:
            self.done = True
            info["state"] = "arrived"
            return Action(vel=(0.0, 0.0, 0.0), info=info)
        if dist > self.face_first_beyond:
            heading = math.atan2(dy, dx)
            e = wrap(heading - yaw)
            if abs(e) > math.radians(25):
                info["state"] = "turning"
                return Action(vel=(0.0, 0.0, self.k_yaw * e), info=info)
            info["state"] = "walking"
            return Action(vel=(self.k_pos * bx, 0.5 * self.k_pos * by, self.k_yaw * e), info=info)
        info["state"] = "final"
        return Action(vel=(self.k_pos * bx, self.k_pos * by, self.k_yaw * wrap(gyaw - yaw)), info=info)
