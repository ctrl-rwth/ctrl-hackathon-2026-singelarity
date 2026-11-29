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

import numpy as np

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

    def __init__(self, goal=(0.0, 0.0, 0.0), waypoints=(), look_at=None, max_fix_age=1.0, keepout=0.30, fence=None, waist_search=True):
        self.goal = goal
        self.look_at = tuple(look_at) if look_at else None
        self.waypoints = [tuple(w[:2]) for w in waypoints]
        self.max_fix_age, self.keepout, self.fence = max_fix_age, keepout, fence
        self.waist_search = waist_search
        self.wp = 0
        self.done = False
        self.aborted = None
        self._close_since = None          # keepout debounce: one noisy pose sample must not latch an abort
        self._at_goal_since = None        # arrival must hold, not be one lucky sample
        self._t_eval = None               # obs.t of the last tick that reached the checks
        self._search_t0 = self._reacq_t0 = None
        self._reacq_dir = 1.0
        self._ws = None                   # active waist sweep (dict) or None
        self._face_yaw = None             # body heading to turn to after the sweep found tags off-centre
        self._settle_t0 = None
        self._init_sweep_done = False     # waist sweep at the start already tried
        self._reacq_sweep_done = False    # waist sweep for the current fix loss already tried

    keepout_hold_s = 0.25                 # abort when inside keepout this long (or at once inside keepout / 2)
    arrive_hold_s = 0.5

    def reset(self, obs: Obs):
        self.done = False
        self.wp = 0
        self.aborted = None
        self._close_since = self._at_goal_since = self._t_eval = None
        self._search_t0 = self._reacq_t0 = None
        self._ws = None
        self._face_yaw = self._settle_t0 = None
        self._init_sweep_done = self._reacq_sweep_done = False

    @staticmethod
    def box_distance(x, y):
        """Distance (m) from (x, y) to the box footprint [0, BOX_L] x [0, BOX_W]; 0 inside."""
        return math.hypot(max(0.0, -x, x - BOX_L), max(0.0, -y, y - BOX_W))

    def act(self, obs: Obs) -> Action:
        info = {"policy": self.name}
        stop = Action(vel=(0.0, 0.0, 0.0), info=info)
        if self.aborted:
            info["state"] = f"ABORT {self.aborted}"
            return self._release_or(obs, info, stop)
        if self.done:                                  # arrived is final: stand, never walk off again on pose noise
            info["state"] = "arrived"
            return stop
        # debounce / arrival timers need consecutive evaluations: forget them across gaps (no fix, waiting, ...)
        if self._t_eval is not None and obs.t - self._t_eval > 0.2:
            self._close_since = self._at_goal_since = None
        fresh = obs.world_xyyaw is not None and (obs.fix_age if obs.fix_age is not None else (0.0 if obs.fix_fresh else 1e9)) <= (self.max_fix_age or 1e9)
        if self._ws is not None and obs.world_xyyaw is None:
            return self._waist_step(obs, info, fresh)  # sweeping at the start (no pose: no fence / keepout to check)
        if obs.world_xyyaw is None:
            if self.waist_search and not self._init_sweep_done:
                self._init_sweep_done = True
                self._start_waist(obs, self.waist_max, "search")
                return self._waist_step(obs, info, fresh)
            return self._search(obs, info, stop)       # never had a fix: turn in place and look for tags
        x, y, yaw = obs.world_xyyaw                     # (estimate; may be stale, see fix_age below)
        if self.fence is not None and not (self.fence[0] <= x <= self.fence[1] and self.fence[2] <= y <= self.fence[3]):
            self.aborted = f"outside fence at ({x:.2f}, {y:.2f})"
            info["state"] = f"ABORT {self.aborted}"
            return self._release_or(obs, info, stop)
        d_box = self.box_distance(x, y)
        self._t_eval = obs.t
        info["box_dist"] = round(d_box, 3)
        info["wp"] = self.wp
        if d_box < self.keepout:
            self._close_since = obs.t if self._close_since is None else self._close_since
            if d_box < self.keepout / 2 or obs.t - self._close_since >= self.keepout_hold_s:
                self.aborted = f"too close to box ({d_box:.2f} m < {self.keepout:.2f} m)"
                info["state"] = f"ABORT {self.aborted}"
                return self._release_or(obs, info, stop)
            info["state"] = f"too close? ({d_box:.2f} m), holding"
            return self._release_or(obs, info, stop)
        self._close_since = None
        self._t_eval = obs.t
        if self._ws is not None:                        # finish the waist sweep (centre + release) before walking
            return self._waist_step(obs, info, fresh)
        if self._face_yaw is not None:                  # tags were seen with the waist turned: turn the body there
            if abs(float(obs.arm_q[self.WAIST_YAW])) > math.radians(8):
                info["state"] = "waiting for waist to centre"
                return stop
            e = wrap(self._face_yaw - yaw)
            if abs(e) > math.radians(10) and not fresh:
                info["state"] = f"turning to where the tags were ({math.degrees(e):+.0f} deg)"
                return Action(vel=(0.0, 0.0, max(-self.search_rate, min(self.search_rate, self.k_yaw * e))), info=info)
            self._face_yaw = None
        age = getattr(obs, "fix_age", None)
        if age is None and not obs.fix_fresh:
            age = float("inf")
        if age is not None and self.max_fix_age is not None and age > self.max_fix_age:
            if age > self.reacquire_after_s:          # look toward look_at, or toward the goal when there is none
                return self._reacquire(obs, x, y, yaw, age, info, stop)
            info["state"] = f"waiting for fix ({age:.1f} s old)"
            return stop
        self._search_t0 = self._reacq_t0 = None        # have a fresh fix: any search is over
        self._reacq_sweep_done = False
        if abs(float(obs.arm_q[self.WAIST_YAW])) > math.radians(8):
            info["state"] = f"waiting for waist to centre ({math.degrees(float(obs.arm_q[self.WAIST_YAW])):+.0f} deg)"
            return stop                                 # never walk with the torso twisted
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

    # -- looking around (the head camera is fixed: turning the body is the only way to point it) --------------
    search_rate = 0.25            # rad/s while turning
    search_turn_s = 1.2           # turn this long (~17 deg) ...
    search_pause_s = 1.0          # ... then stand still this long: sharp frames for the tag detector (blur kills it)
    reacquire_after_s = 3.0       # fix lost this long during the walk: turn toward the box and sweep
    reacquire_sweep = math.radians(40)

    def _step_turn(self, t, t0, direction):
        """Step-and-pause turning: returns the yaw rate for time t in a pattern started at t0."""
        period = self.search_turn_s + self.search_pause_s
        return direction * self.search_rate if (t - t0) % period < self.search_turn_s else 0.0

    def _search(self, obs, info, stop):
        """No fix since the start: turn left in place, ~17 deg per step with pauses, until tags give a fix;
        give up (stand still) after a full turn. Rotation only: with no pose there is nothing safe to walk to."""
        if abs(float(obs.arm_q[self.WAIST_YAW])) > math.radians(8):
            info["state"] = "searching: waiting for waist to centre"
            return stop
        if self._search_t0 is None:
            self._search_t0 = obs.t
        el = obs.t - self._search_t0
        period = self.search_turn_s + self.search_pause_s
        turned = (int(el // period) * self.search_turn_s + min(el % period, self.search_turn_s)) * self.search_rate
        if turned >= 2 * math.pi:
            info["state"] = "search failed: no tags after a full turn"
            return stop
        info["state"] = f"searching (turned {math.degrees(turned):.0f} deg)"
        return Action(vel=(0.0, 0.0, self._step_turn(obs.t, self._search_t0, +1.0)), info=info)

    def _reacquire(self, obs, x, y, yaw, age, info, stop):
        """Fix lost mid-walk: turn (in place) to face the look-at point from the dead-reckoned pose, then sweep
        +-reacquire_sweep around it in step-and-pause turns until a fix comes back."""
        if abs(float(obs.arm_q[self.WAIST_YAW])) > math.radians(8):
            info["state"] = "reacquiring: waiting for waist to centre"
            return stop
        lx, ly = self.look_at if self.look_at is not None else self.goal[:2]
        face = math.atan2(ly - y, lx - x)
        e = wrap(face - yaw)
        if self._reacq_t0 is None:
            if abs(e) > math.radians(10):
                self._settle_t0 = None
                info["state"] = f"reacquiring: turning to the box ({math.degrees(e):+.0f} deg, fix {age:.0f} s old)"
                return Action(vel=(0.0, 0.0, max(-self.search_rate, min(self.search_rate, self.k_yaw * e))), info=info)
            if self.waist_search and not self._reacq_sweep_done:
                self._settle_t0 = obs.t if self._settle_t0 is None else self._settle_t0
                if obs.t - self._settle_t0 < self.settle_s:     # let the gait come to rest before arm_sdk takes the waist
                    info["state"] = "reacquiring: settling before the waist sweep"
                    return stop
                self._reacq_sweep_done = True
                self._start_waist(obs, self.waist_reacq_max, "reacquire")
                return self._waist_step(obs, info, False)
            self._reacq_t0, self._reacq_dir = obs.t, +1.0
        # sweep: reverse direction at the +-limit
        if e < -self.reacquire_sweep:
            self._reacq_dir = +1.0
        elif e > self.reacquire_sweep:
            self._reacq_dir = -1.0
        info["state"] = f"reacquiring: sweeping ({math.degrees(-e):+.0f} deg off the box, fix {age:.0f} s old)"
        return Action(vel=(0.0, 0.0, -self._step_turn(obs.t, self._reacq_t0, self._reacq_dir)), info=info)

    # -- looking around with the waist (the head camera sits on the torso; the waist yaw turns it without stepping) --
    WAIST_YAW = 14                # index of waist_yaw in Action.arm_q / Obs.arm_q (g1/joints.ARM_SDK_JOINTS)
    waist_max = math.radians(75)  # sweep +-75 deg at the start (camera +-30 deg: sees up to ~105 deg off; joint allows 150)
    waist_reacq_max = math.radians(50)
    settle_s = 0.5                # stand still this long after a body turn before arm_sdk takes the waist
    waist_step = math.radians(25)        # camera sees +-30 deg: 25 deg steps still overlap
    waist_rate = 0.5              # rad/s between steps
    waist_hold_s = 0.6            # still at each step: sharp frames for the tag detector
    waist_ramp_s = 1.0            # arm_sdk weight ramp in / out (the locomotion controller owns the waist otherwise)

    def _start_waist(self, obs, amp, purpose):
        n = int(round(amp / self.waist_step))
        k = [i for i in range(1, n + 1)] + [i for i in range(n - 1, -n - 1, -1)] + [i for i in range(-n + 1, 1)]
        self._ws = {"mode": "ramp_in", "t0": obs.t, "t_last": obs.t, "hold": np.asarray(obs.arm_q, float).copy(),
                    "cmd": float(obs.arm_q[self.WAIST_YAW]), "targets": [i * self.waist_step for i in k], "idx": 0,
                    "t_reached": None, "purpose": purpose, "found": False}

    def _release_or(self, obs, info, stop):
        """While a waist sweep is active, any stop / abort first hands the waist back (centre, ramp weight to 0)
        instead of leaving arm_sdk owning a twisted torso. Velocity stays zero; the given state text is kept."""
        if self._ws is None:
            return stop
        if self._ws["mode"] in ("ramp_in", "sweep"):
            self._ws["mode"] = "center"
        state = info.get("state", "")
        a = self._waist_step(obs, info, False)
        a.info["state"] = f"{state} (releasing waist {math.degrees(self._ws['cmd']) if self._ws else 0.0:+.0f} deg)"
        return a

    def _waist_step(self, obs, info, fresh):
        """One tick of the waist sweep. Velocity is always zero; arms + waist roll/pitch are held where they were."""
        w = self._ws
        dt = max(0.0, obs.t - w["t_last"]); w["t_last"] = obs.t
        if fresh and w["mode"] in ("ramp_in", "sweep"):
            w["found"] = True; w["mode"] = "center"             # tags seen: stop looking, centre and hand back
            if obs.world_xyyaw is not None and abs(w["cmd"]) > math.radians(10):
                self._face_yaw = obs.world_xyyaw[2] + float(obs.arm_q[self.WAIST_YAW])   # body heading that looks there
        weight = 1.0
        if w["mode"] == "ramp_in":
            weight = min(1.0, (obs.t - w["t0"]) / self.waist_ramp_s)
            if weight >= 1.0:
                w["mode"] = "sweep"
        elif w["mode"] in ("sweep", "center"):
            tgt = 0.0 if w["mode"] == "center" else w["targets"][w["idx"]]
            step = self.waist_rate * dt
            w["cmd"] += max(-step, min(step, tgt - w["cmd"]))
            if abs(tgt - w["cmd"]) < 1e-6:
                if w["mode"] == "center":
                    w["mode"], w["t0"] = "ramp_out", obs.t
                else:
                    w["t_reached"] = obs.t if w["t_reached"] is None else w["t_reached"]
                    if obs.t - w["t_reached"] >= self.waist_hold_s:
                        w["idx"] += 1; w["t_reached"] = None
                        if w["idx"] >= len(w["targets"]):
                            w["mode"] = "center"                     # full sweep, nothing found
        if w["mode"] == "ramp_out":
            weight = max(0.0, 1.0 - (obs.t - w["t0"]) / self.waist_ramp_s)
            if weight <= 0.0:
                self._ws = None                                      # released: the walking controller owns the waist
        q = w["hold"].copy(); q[self.WAIST_YAW] = w["cmd"]
        info["state"] = (f"looking around ({w['purpose']}, waist {math.degrees(w['cmd']):+.0f} deg, {w['mode']}"
                         + (", tags found" if w["found"] else "") + ")")
        info["waist_cmd_deg"] = round(math.degrees(w["cmd"]), 1)
        return Action(arm_q=q, weight=weight, vel=(0.0, 0.0, 0.0), info=info)

    def _move_facing(self, x, y, yaw, tx, ty, heading, info):
        """Translate toward (tx, ty) in the body frame while turning to `heading`. Speed vector is scaled as a
        whole (not clipped per axis) so the robot keeps moving straight at the target; vy is the slow axis."""
        dx, dy = tx - x, ty - y
        bx = math.cos(yaw) * dx + math.sin(yaw) * dy
        by = -math.sin(yaw) * dx + math.cos(yaw) * dy
        vx, vy = self.k_pos * bx, self.k_pos * by
        scale = max(1.0, abs(vx) / self.v_fwd, abs(vy) / self.v_side)
        return Action(vel=(vx / scale, vy / scale, self.k_yaw * wrap(heading - yaw)), info=info)
