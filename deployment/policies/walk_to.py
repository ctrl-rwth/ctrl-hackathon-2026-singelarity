"""Walk to a goal pose in the tag/world frame, optionally through pass-through waypoints (--via X Y, repeatable).
Needs --tags and --goal; stops when no fresh fix. Waypoints are reached position-only (within wp_tol), then the
next target takes over; only the final goal gets a heading.

With look_at (--look-at X Y) the robot keeps its head pointed at that world point while it moves (sidestepping
as needed) instead of turning to face its direction of travel, so the fixed head camera keeps the tags in view.
The final alignment near the goal still uses the goal heading.

Safety (all from config/walk_plan.json via --plan, or the defaults below):
  max_fix_age  only move while the last absolute fix (tags / lidar) is younger than this; otherwise stand still
               and wait ("waiting for fix"). G1 odometry is ~30 % off in distance (walk03), so blind walking drifts.
  keepout      stop for good if the torso gets closer than this to the box footprint ("ABORT too close to box").
  fence        stop for good if the pose leaves (x_min, x_max, y_min, y_max) ("ABORT outside fence").
Aborts latch: the policy sends zero velocity until restarted."""
import math

from g1.boxfit import BOX_L, BOX_W
from g1.geometry import wrap
from g1.types import Action, Obs


class WalkToPolicy:
    name = "walk_to"
    k_pos, k_yaw = 0.6, 1.0
    tol_pos, tol_yaw = 0.10, math.radians(8)
    face_first_beyond = 0.4      # further than this: turn towards the goal before walking
    wp_tol = 0.15                # waypoint counts as reached within this distance
    v_fwd, v_side = 0.3, 0.2     # speed scaling in look_at mode (robot.act clamps to --max-vel as well)

    def __init__(self, goal=(0.0, 0.0, 0.0), waypoints=(), look_at=None, max_fix_age=1.0, keepout=0.30, fence=None):
        self.goal = goal
        self.look_at = tuple(look_at) if look_at else None
        self.waypoints = [tuple(w[:2]) for w in waypoints]
        self.max_fix_age, self.keepout, self.fence = max_fix_age, keepout, fence
        self.wp = 0
        self.done = False
        self.aborted = None
        self._close_since = None          # keepout debounce: one noisy pose sample must not latch an abort
        self._at_goal_since = None        # arrival must hold, not be one lucky sample
        self._t_eval = None               # obs.t of the last tick that reached the checks

    keepout_hold_s = 0.25                 # abort when inside keepout this long (or at once inside keepout / 2)
    arrive_hold_s = 0.5

    def reset(self, obs: Obs):
        self.done = False
        self.wp = 0
        self.aborted = None
        self._close_since = self._at_goal_since = self._t_eval = None

    @staticmethod
    def box_distance(x, y):
        """Distance (m) from (x, y) to the box footprint [0, BOX_L] x [0, BOX_W]; 0 inside."""
        return math.hypot(max(0.0, -x, x - BOX_L), max(0.0, -y, y - BOX_W))

    def act(self, obs: Obs) -> Action:
        info = {"policy": self.name}
        stop = Action(vel=(0.0, 0.0, 0.0), info=info)
        if self.aborted:
            info["state"] = f"ABORT {self.aborted}"
            return stop
        if self.done:                                  # arrived is final: stand, never walk off again on pose noise
            info["state"] = "arrived"
            return stop
        # debounce / arrival timers need consecutive evaluations: forget them across gaps (no fix, waiting, ...)
        if self._t_eval is not None and obs.t - self._t_eval > 0.2:
            self._close_since = self._at_goal_since = None
        if obs.world_xyyaw is None or not obs.fix_fresh:
            info["state"] = "no fix"
            return stop
        x, y, yaw = obs.world_xyyaw
        if self.fence is not None and not (self.fence[0] <= x <= self.fence[1] and self.fence[2] <= y <= self.fence[3]):
            self.aborted = f"outside fence at ({x:.2f}, {y:.2f})"
            info["state"] = f"ABORT {self.aborted}"
            return stop
        d_box = self.box_distance(x, y)
        self._t_eval = obs.t
        info["box_dist"] = round(d_box, 3)
        info["wp"] = self.wp
        if d_box < self.keepout:
            self._close_since = obs.t if self._close_since is None else self._close_since
            if d_box < self.keepout / 2 or obs.t - self._close_since >= self.keepout_hold_s:
                self.aborted = f"too close to box ({d_box:.2f} m < {self.keepout:.2f} m)"
                info["state"] = f"ABORT {self.aborted}"
                return stop
            info["state"] = f"too close? ({d_box:.2f} m), holding"
            return stop
        self._close_since = None
        self._t_eval = obs.t
        age = getattr(obs, "fix_age", None)
        if age is not None and self.max_fix_age is not None and age > self.max_fix_age:
            info["state"] = f"waiting for fix ({age:.1f} s old)"
            return stop
        while self.wp < len(self.waypoints) and math.hypot(self.waypoints[self.wp][0] - x, self.waypoints[self.wp][1] - y) < self.wp_tol:
            self.wp += 1
        if self.look_at is not None:
            tx, ty = self.waypoints[self.wp] if self.wp < len(self.waypoints) else self.goal[:2]
            dist = math.hypot(tx - x, ty - y)
            if self.wp < len(self.waypoints) or dist > self.face_first_beyond:
                info["target"] = f"waypoint {self.wp + 1}/{len(self.waypoints)}" if self.wp < len(self.waypoints) else "goal"
                info["state"] = "walking (facing look_at)"
                return self._move_facing(x, y, yaw, tx, ty, math.atan2(self.look_at[1] - y, self.look_at[0] - x), info)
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
            self._at_goal_since = obs.t if self._at_goal_since is None else self._at_goal_since
            if obs.t - self._at_goal_since >= self.arrive_hold_s:
                self.done = True
                info["state"] = "arrived"
                return Action(vel=(0.0, 0.0, 0.0), info=info)
        else:
            self._at_goal_since = None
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

    def _move_facing(self, x, y, yaw, tx, ty, heading, info):
        """Translate toward (tx, ty) in the body frame while turning to `heading`. Speed vector is scaled as a
        whole (not clipped per axis) so the robot keeps moving straight at the target; vy is the slow axis."""
        dx, dy = tx - x, ty - y
        bx = math.cos(yaw) * dx + math.sin(yaw) * dy
        by = -math.sin(yaw) * dx + math.cos(yaw) * dy
        vx, vy = self.k_pos * bx, self.k_pos * by
        scale = max(1.0, abs(vx) / self.v_fwd, abs(vy) / self.v_side)
        return Action(vel=(vx / scale, vy / scale, self.k_yaw * wrap(heading - yaw)), info=info)
