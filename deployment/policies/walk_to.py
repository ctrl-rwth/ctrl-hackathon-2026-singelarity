"""Walk to a goal pose in the tag/world frame, optionally through pass-through waypoints (--via X Y, repeatable).
Needs --tags and --goal; stops when no fresh fix. Waypoints are reached position-only (within wp_tol), then the
next target takes over; only the final goal gets a heading."""
import math

from g1.geometry import wrap
from g1.types import Action, Obs


class WalkToPolicy:
    name = "walk_to"
    k_pos, k_yaw = 0.6, 1.0
    tol_pos, tol_yaw = 0.10, math.radians(8)
    face_first_beyond = 0.4      # further than this: turn towards the goal before walking
    wp_tol = 0.15                # waypoint counts as reached within this distance

    def __init__(self, goal=(0.0, 0.0, 0.0), waypoints=()):
        self.goal = goal
        self.waypoints = [tuple(w[:2]) for w in waypoints]
        self.wp = 0
        self.done = False

    def reset(self, obs: Obs):
        self.done = False
        self.wp = 0

    def act(self, obs: Obs) -> Action:
        info = {"policy": self.name}
        if obs.world_xyyaw is None or not obs.fix_fresh:
            info["state"] = "no fix"
            return Action(vel=(0.0, 0.0, 0.0), info=info)
        x, y, yaw = obs.world_xyyaw
        while self.wp < len(self.waypoints) and math.hypot(self.waypoints[self.wp][0] - x, self.waypoints[self.wp][1] - y) < self.wp_tol:
            self.wp += 1
        if self.wp < len(self.waypoints):
            wx, wy = self.waypoints[self.wp]
            dx, dy = wx - x, wy - y
            heading = math.atan2(dy, dx)
            e = wrap(heading - yaw)
            info["target"] = f"waypoint {self.wp + 1}/{len(self.waypoints)}"
            if abs(e) > math.radians(25):
                info["state"] = "turning"
                return Action(vel=(0.0, 0.0, self.k_yaw * e), info=info)
            info["state"] = "walking"
            bx = math.cos(yaw) * dx + math.sin(yaw) * dy
            by = -math.sin(yaw) * dx + math.cos(yaw) * dy
            return Action(vel=(self.k_pos * bx, 0.5 * self.k_pos * by, self.k_yaw * e), info=info)
        info["target"] = "goal"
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
