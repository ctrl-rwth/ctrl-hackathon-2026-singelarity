"""Compare G1 Inspire-hand contact faces on squaring pushes and single-hand side pushes.

Evaluates 4 hand orientations/contact faces in the full-G1 Level B MuJoCo scene (`mix` slab
with widthwise squeeze + soft tray contact give, mu = 1.3, elliptic cone + impratio = 10):

    closed_fist_back   Current press.py default (--face back, sweep_contact 0.07, fingers closed 1.4)
    flat_palm          Open palm facing the slab along the push direction, fingers pointing up
    side_pinky         Little-finger (ulnar) edge facing the slab, palm down, fingers closed 1.4
    wrist_underside    Wrist underside behind the hand (along -0.02, face back, fingers closed 1.4)

On the two key moves:
    (a) Squaring push: two hands come down 4 cm in front of the near face at x = +-0.25 m,
        height = +3 cm above rim, and push 10 cm away from the robot (on near-edge-up slabs at
        across=-3 cm, yaw=0 deg and yaw=2 deg).
    (b) Single-hand side push (16 cm) on a slab lying on the rails (toward slab at across=-8 cm,
        and diagonal slab at across=-6 cm, yaw=+10 deg).

Reports per (move, face): reachability/covered_cm, seated?, slab displacement, aborts,
and peak contact force on every finger group (thumb/index/middle/ring/pinky), hand base,
and wrist/forearm links.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import g1_arms as g
import press
from sim import press_in as pi
import slab_policy as sp

DIMS = pi.DIMS
FINGER_GROUPS = ("thumb", "index", "middle", "ring", "pinky")


# ---- Hand-face definitions & orientation-aware IK solver

FACE_CONFIGS = {
    "closed_fist_back": {
        "mode": "press_default",
        "face": "back",
        "along": 0.07,
        "fingers": 1.4,
        "label": "Closed fist / back down (default)",
    },
    "wrist_underside": {
        "mode": "press_default",
        "face": "back",
        "along": -0.02,
        "fingers": 1.4,
        "label": "Wrist underside (fingers up)",
    },
    "palm_down_open": {
        "mode": "press_default",
        "face": "palm",
        "along": 0.07,
        "fingers": 0.0,
        "label": "Open palm facing down (--face palm)",
    },
    "flat_palm": {
        "mode": "oriented",
        "face": "palm",
        "along": 0.045,
        "fingers": 0.0,
        "z_offset": 0.03,
        "label": "Flat palm facing slab (+X, fingers inward/up)",
    },
    "side_pinky": {
        "mode": "oriented",
        "face": "palm",
        "along": 0.045,
        "fingers": 1.4,
        "z_offset": 0.03,
        "label": "Side of hand (little-finger edge down, palm inward)",
    },
}


def _hand_ulnar_local(side):
    """Unit vector in hand_base_link frame pointing toward the little-finger (ulnar) edge."""
    return np.array([0.0, 0.0, -1.0 if side == "left" else 1.0], float)


def _solve_oriented_hand(body, side, target, seed, push_dir_world, face_name, twist=0.0, iterations=150):
    """Exact SO(3) log-map DLS IK for custom hand orientations.

    - flat_palm:  palm normal -> +push_dir_world; fingers -> inward (left:-Y, right:+Y)
    - side_pinky: ulnar (pinky) edge -> -Z (down); palm normal -> inward (left:-Y, right:+Y),
                  so the blade/little-finger side sweeps horizontally with thumb on top.
    """
    q = body.clamp(np.array(seed, float))
    free = np.zeros(len(g.JOINTS), bool)
    free[g.SIDES[side]] = True
    lower, upper = body.lower + 0.02, body.upper - 0.02
    if twist:
        free[0] = True
        lower[0], upper[0] = max(lower[0], -twist), min(upper[0], twist)
    cols = np.where(free)[0]
    posture = q.copy()

    push_u = np.asarray(push_dir_world, float)
    push_u = push_u / max(1e-9, np.linalg.norm(push_u))
    down_u = np.array([0.0, 0.0, -1.0])
    inward_u = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])

    fingers_loc = np.array([0.0, -1.0, 0.0])
    palm_loc = np.array([-1.0, 0.0, 0.0])
    ulnar_loc = _hand_ulnar_local(side)

    if face_name == "flat_palm":
        p_loc, p_des = palm_loc, push_u
        s_loc, s_des = fingers_loc, inward_u
    elif face_name == "side_pinky":
        p_loc, p_des = ulnar_loc, down_u
        s_loc, s_des = palm_loc, inward_u
    else:
        raise ValueError(face_name)

    B_loc = np.column_stack([p_loc, s_loc, np.cross(p_loc, s_loc)])
    B_des = np.column_stack([p_des, s_des, np.cross(p_des, s_des)])
    R_des = B_des @ B_loc.T

    site_id = body.sites[side]
    body_id = body.model.site_bodyid[site_id]
    jacp = np.zeros((3, body.model.nv))
    jacr = np.zeros((3, body.model.nv))

    for _ in range(iterations):
        body._set(q)
        mujoco.mj_jacSite(body.model, body.data, jacp, jacr, site_id)
        R = body.data.xmat[body_id].reshape(3, 3)
        R_err = R_des @ R.T
        tr = float(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0))
        theta = float(np.arccos(tr))
        if theta < 1e-6:
            w = np.zeros(3)
        elif theta > np.pi - 1e-3:
            axis = np.sqrt(np.maximum(0.0, (np.diag(R_err) + 1.0) / 2.0))
            w = theta * axis / max(1e-9, np.linalg.norm(axis))
        else:
            w = (theta / (2.0 * np.sin(theta))) * np.array([
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ])
        err = np.concatenate([target - body.data.site_xpos[site_id], 0.35 * w])
        J = np.vstack([jacp[:, body.dadr], 0.35 * jacr[:, body.dadr]])[:, cols]
        pinv = J.T @ np.linalg.inv(J @ J.T + 2e-4 * np.eye(6))
        step = pinv @ err + (np.eye(len(cols)) - pinv @ J) @ (0.10 * (posture[cols] - q[cols]))
        q[cols] = np.clip(q[cols] + np.clip(step, -0.2, 0.2), lower[cols], upper[cols])

    body._set(q)
    R = body.data.xmat[body_id].reshape(3, 3)
    pos_err = float(np.linalg.norm(target - body.data.site_xpos[site_id]))
    R_err = R_des @ R.T
    ang_err = float(np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)))
    return q, pos_err, ang_err


def _plan_oriented_sweep_single(body, checker, cfg, layout, sweep, face_name, rng, twist=0.0):
    """Plan a single-arm sweep with custom hand orientation (`flat_palm` or `side_pinky`)."""
    x, y, height, heading, length = sweep
    along, inward = -x, y + press.BLOCK_HALF_WIDTH - press.TRAY["rim_width"]
    step = np.array([np.sin(heading), -np.cos(heading)])
    yaw = np.radians(cfg.yaw_deg)
    direction = np.array([np.cos(yaw) * step[0] - np.sin(yaw) * step[1],
                          np.sin(yaw) * step[0] + np.cos(yaw) * step[1], 0.0])
    side = "left" if press.tray_point(cfg, along, inward, 0.0)[1] >= 0 else "right"
    ready = layout["ready"]
    arm = g.SIDES[side]

    def pt(travelled, above):
        return press.tray_point(cfg, along + travelled * step[1], inward + travelled * step[0], above)

    # Multi-start IK at sweep start
    start_cands = []
    for attempt in range(20):
        seed = ready.copy()
        if attempt > 0:
            seed[arm] = ready[arm] + rng.normal(0, 0.6, 7)
            seed = body.clamp(seed)
        q, perr, aerr = _solve_oriented_hand(body, side, pt(0.0, height), seed, direction, face_name, twist=twist)
        if perr <= 0.008 and aerr <= np.radians(22) and checker.clear(q):
            score = -aerr - 0.3 * float(np.abs(q[arm] - ready[arm]).mean())
            start_cands.append((score, q))
    start_cands.sort(key=lambda item: -item[0])

    def climb(q_bot, travelled):
        poses = []
        q = q_bot
        for above in np.arange(height + 0.02, cfg.sweep_approach + 1e-9, 0.02):
            q_next, perr, aerr = _solve_oriented_hand(body, side, pt(travelled, above), q, direction, face_name,
                                                      twist=twist, iterations=70)
            if perr > 0.012 or aerr > np.radians(30) or not checker.clear(q_next):
                return None
            q = press.with_arm(ready, q_next, side)
            poses.append(q)
        return poses

    best = None
    for _, q0 in start_cands[:6]:
        down = climb(q0, 0.0)
        if not down:
            continue
        enter_route = checker.route(ready, down[-1])
        if enter_route is None:
            continue
        path, q, covered = [], q0, 0.0
        for travelled in np.arange(0.01, length + 1e-9, 0.01):
            q_next, perr, aerr = _solve_oriented_hand(body, side, pt(travelled, height), q, direction, face_name,
                                                      twist=twist, iterations=70)
            if perr > 0.008 or aerr > np.radians(25) or not checker.clear(q_next):
                break
            q, covered = q_next, float(travelled)
            path.append(press.with_arm(ready, q, side))
        up = climb(q, covered)
        leave_route = checker.route(up[-1], ready) if up else None
        if up is None or leave_route is None:
            continue
        if best is None or covered > best["covered"]:
            best = {
                "side": side,
                "enter": enter_route + down[-2::-1] + [press.with_arm(ready, q0, side)],
                "along": path,
                "leave": up + leave_route,
                "covered": covered,
                "direction": direction,
            }
        if covered >= length - 0.011:
            break

    if best is None:
        raise g.Abort(f"{face_name}: {side} hand cannot plan sweep")
    return best


def _plan_face_sweep(body, checker, cfg, layout, sweep, face_name, bimanual, rng):
    """Plan a single-hand or mirrored-bimanual sweep for any of the 4 faces."""
    fcfg = FACE_CONFIGS[face_name]
    if fcfg["mode"] == "press_default":
        if bimanual:
            return press.plan_bimanual_sweep(body, checker, cfg, layout, sweep, rng)
        return press.plan_sweep(body, checker, cfg, layout, sweep, rng, on_top=False)

    if not bimanual:
        return _plan_oriented_sweep_single(body, checker, cfg, layout, sweep, face_name, rng,
                                           twist=np.radians(cfg.sweep_twist_deg))

    x, y, height, heading, length = sweep
    x_abs = abs(x)
    left = _plan_oriented_sweep_single(body, checker, cfg, layout, (-x_abs, y, height, heading, length),
                                       face_name, rng, twist=0.0)
    right = _plan_oriented_sweep_single(body, checker, cfg, layout, (x_abs, y, height, heading, length),
                                        face_name, rng, twist=0.0)

    def combine(ql_list, qr_list):
        n = max(len(ql_list), len(qr_list))
        out = []
        for i in range(n):
            ql = ql_list[min(i, len(ql_list) - 1)]
            qr = qr_list[min(i, len(qr_list) - 1)]
            q = layout["ready"].copy()
            q[g.SIDES["left"]] = ql[g.SIDES["left"]]
            q[g.SIDES["right"]] = qr[g.SIDES["right"]]
            if not checker.clear(q):
                raise g.Abort(f"{face_name}: bimanual collision")
            out.append(q)
        return out

    n_along = min(len(left["along"]), len(right["along"]))
    return {
        "side": "both",
        "enter": combine(left["enter"], right["enter"]),
        "along": combine(left["along"][:n_along], right["along"][:n_along]) if n_along else [],
        "leave": combine(left["leave"], right["leave"]),
        "covered": min(left["covered"], right["covered"]),
        "direction": left["direction"],
    }


# ---- Per-finger / hand-base contact force tracker

def _make_detailed_robot(directory, cfg, slab_kind="mix", friction=1.3, fingers=1.4):
    class DetailedForceRobot(g.SimRobot):
        def __init__(self):
            super().__init__(directory, pi.add_press_in_scene(cfg, slab_kind=slab_kind, friction=friction, soft_tray=True),
                             viewer=False, fingers=fingers, face=cfg.face)
            self.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
            self.model.opt.impratio = 10.0
            self.slab_body_ids = {
                b for b in range(self.model.nbody)
                if self.model.body(b).name.startswith(("slab", "section_", "pad_"))
            }
            self.tray_body_id = self.model.body("trays").id
            self.body_group = {}
            for b in range(self.model.nbody):
                name = self.model.body(b).name
                if name in ("L_hand_base_link", "R_hand_base_link"):
                    self.body_group[b] = "hand_base"
                elif "wrist" in name or "elbow" in name:
                    self.body_group[b] = "wrist_arm"
                else:
                    for fg in FINGER_GROUPS:
                        if f"_{fg}_" in name:
                            self.body_group[b] = fg
                            break
            self.finger_act_ids = [
                self.model.actuator(f"{prefix}_{motor}").id
                for prefix in "LR" for motor in g.FINGER_MOTORS[2:]
            ]
            self.fingers_val = fingers
            self.reset_peaks()

        def reset_peaks(self, enabled=True):
            self.track = enabled
            self.peaks = {k: 0.0 for k in (*FINGER_GROUPS, "hand_base", "wrist_arm", "total_robot")}

        def reset_arm_pose(self, q_pose):
            mujoco.mj_resetData(self.model, self.data)
            for aid in self.finger_act_ids:
                self.data.ctrl[aid] = self.fingers_val
            self.data.qpos[self.qadr] = q_pose
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self.command(q_pose, np.zeros(17), g.KP, g.KD, np.zeros(17), 1.0)

        def tick(self):
            super().tick()
            if not self.track:
                return
            step_sum = {k: 0.0 for k in (*FINGER_GROUPS, "hand_base", "wrist_arm", "total_robot")}
            wrench = np.zeros(6)
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                b1 = self.model.geom_bodyid[c.geom1]
                b2 = self.model.geom_bodyid[c.geom2]
                in1, in2 = b1 in self.slab_body_ids, b2 in self.slab_body_ids
                if in1 == in2:
                    continue
                other = b2 if in1 else b1
                if other in (0, self.tray_body_id):
                    continue
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                f = float(np.linalg.norm(wrench[:3]))
                step_sum["total_robot"] += f
                grp = self.body_group.get(other)
                if grp is not None:
                    step_sum[grp] += f
            for k, v in step_sum.items():
                if v > self.peaks[k]:
                    self.peaks[k] = v

    return DetailedForceRobot()


# ---- Trial runner

def _build_body_for_face(directory, face_name):
    fcfg = FACE_CONFIGS[face_name]
    return g.Body(directory, fcfg["face"], along=fcfg["along"])


def _run_top_press_slide(player, body, checker, cfg, layout, near_face_y, length=0.10,
                         press_force=22.0, push_force=30.0):
    """Human-style down-and-away press-slide on top of a near-edge-up slab.

    Two hands come down at x = +-0.25 m, 6 cm inside the near edge, aiming ~10 cm below the
    raised top surface (target z = +0.01 m above rim) until `press_force` per arm is reached,
    then slide `length` away from the robot while continuing downward to `z = -0.01 m` above rim.
    """
    rng = np.random.default_rng(0)
    y0 = near_face_y + 0.06
    # Plan two mirrored down-and-away trajectories: descend from approach -> +0.01 m, slide +length -> -0.01 m
    sides_plans = {}
    for side, x_val in (("left", -0.25), ("right", +0.25)):
        along = -x_val
        inward0 = y0 + press.BLOCK_HALF_WIDTH - press.TRAY["rim_width"]
        ready = layout["ready"]
        band = np.radians(cfg.fingers_up_deg)
        # Solve vertical descent column from approach down to +0.01 m above rim (10 cm below raised top!)
        start_cands = press.candidates(body, checker, cfg, side, press.tray_point(cfg, along, inward0, 0.01),
                                       ready, ready, rng, starts=16, twist=0.0)
        if not start_cands:
            raise g.Abort(f"top_press_slide: {side} cannot reach press start")
        q_low = start_cands[0]
        up_poses = []
        q = q_low
        for h in np.arange(0.02, cfg.sweep_approach + 1e-9, 0.01):
            qn, err, viol = body.solve(side, press.tray_point(cfg, along, inward0, h), q,
                                       fingers_up=band, bank=np.radians(8), posture=q, iterations=60)
            if err > press.REACHED or viol > 0.02 or not checker.clear(qn):
                raise g.Abort(f"top_press_slide: {side} blocked during descent at h={h:.2f}")
            q = press.with_arm(ready, qn, side)
            up_poses.append(q)
        enter_route = checker.route(ready, up_poses[-1])
        if enter_route is None:
            raise g.Abort(f"top_press_slide: {side} no clear enter route")
        # Now plan diagonal slide from (inward0, +0.01) to (inward0 + length, -0.01)
        slide_poses = []
        q = q_low
        covered = 0.0
        for s in np.arange(0.01, length + 1e-9, 0.01):
            frac = s / length
            h_s = 0.01 - 0.02 * frac
            qn, err, viol = body.solve(side, press.tray_point(cfg, along, inward0 + s, h_s), q,
                                       fingers_up=band, bank=np.radians(8), posture=q, iterations=60)
            if err > press.REACHED or viol > 0.02 or not checker.clear(qn):
                break
            q = press.with_arm(ready, qn, side)
            slide_poses.append(q)
            covered = float(s)
        # Retreat straight up from end of slide
        retreat = []
        for h in np.arange(0.01, cfg.sweep_approach + 1e-9, 0.02):
            qn, err, viol = body.solve(side, press.tray_point(cfg, along, inward0 + covered, h), q,
                                       fingers_up=band, bank=np.radians(8), posture=q, iterations=60)
            if err > press.REACHED or viol > 0.02 or not checker.clear(qn):
                break
            q = press.with_arm(ready, qn, side)
            retreat.append(q)
        sides_plans[side] = {
            "approach": enter_route,
            "down": list(reversed(up_poses[:-1])) + [press.with_arm(ready, q_low, side)],
            "slide": slide_poses,
            "retreat": retreat + [ready],
            "covered": covered,
        }

    def combine(kl, kr):
        n = max(len(kl), len(kr))
        out = []
        for i in range(n):
            ql = kl[min(i, len(kl) - 1)]
            qr = kr[min(i, len(kr) - 1)]
            q = layout["ready"].copy()
            q[g.SIDES["left"]] = ql[g.SIDES["left"]]
            q[g.SIDES["right"]] = qr[g.SIDES["right"]]
            if not checker.clear(q):
                raise g.Abort("top_press_slide: bimanual collision")
            out.append(q)
        return out

    L, R = sides_plans["left"], sides_plans["right"]
    approach = combine(L["approach"], R["approach"])
    down = combine(L["down"], R["down"])
    n_slide = min(len(L["slide"]), len(R["slide"]))
    slide = combine(L["slide"][:n_slide], R["slide"][:n_slide]) if n_slide else []
    retreat = combine(L["retreat"], R["retreat"])
    covered = min(L["covered"], R["covered"])

    # Execute: move to approach -> descend until press_force limit -> slide down-and-away with push guard -> lift
    soft = np.ones(17)
    for s in ("left", "right"):
        soft[g.SIDES[s]] = cfg.press_gain
    player.move(approach, label="top_slide approach")
    touches = [press.Touch(body, cfg, s, press_force) for s in ("left", "right")]
    down_out = player.move(down, label="top_slide down", speed=cfg.press_speed, gain=soft,
                           guard=lambda q, qd, kp: (max(t(q, qd, kp)[0] for t in touches),
                                                    any(t(q, qd, kp)[1] for t in touches)),
                           settle=0.15)
    stopped = None
    # Slide away from robot (+X in world frame), keeping downward pressure while guarding total lateral+vertical load
    if slide:
        direction = np.array([1.0, 0.0, 0.0])
        zero = []

        def slide_guard(q, qd, kp):
            lat = sum(-body.push_force(s, q, (kp * (qd - q))[g.SIDES[s]], direction) for s in ("left", "right"))
            if len(zero) < 8:
                zero.append(lat)
                return 0.0, False
            net = lat - float(np.median(zero))
            return net, net > 2.0 * push_force

        if player.move(slide, label="top_slide push", speed=cfg.press_speed, gain=soft,
                       guard=slide_guard, settle=0.25) == "guard":
            stopped = "slide push limit"
        player.hold(0.4, label="top_slide hold", gain=soft)
    player.move(retreat, label="top_slide retreat", gain=soft)
    return round(100.0 * covered, 1), stopped or ("press limit then slid" if down_out == "guard" else None)


def _eval_worker(job):
    model_dir, move_name, move_spec, face_name, friction, sweep_approach = job
    fcfg = FACE_CONFIGS[face_name]
    cfg = press.parse([
        "sweep", "--model-dir", model_dir,
        "--face", fcfg["face"],
        "--sweep-contact", str(fcfg["along"]),
        "--sim-fingers", str(fcfg["fingers"]),
        "--approach", str(sweep_approach),
        "--sweep-approach", str(sweep_approach),
        "--push-force", "35.0",
    ])
    directory = g.model_directory(cfg.model_dir)
    body = _build_body_for_face(directory, face_name)
    checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    layout = press.plan(body, checker, cfg)
    if layout is None:
        # Fallback: plan ready pose with default back wrist
        wrist = g.Body(directory, "back")
        cfg_back = press.parse(["sweep", "--model-dir", model_dir, "--face", "back",
                                "--sim-fingers", str(fcfg["fingers"]),
                                "--approach", str(sweep_approach), "--sweep-approach", str(sweep_approach)])
        checker = press.Checker(press.TrayScene(directory, cfg_back), cfg_back)
        layout = press.plan(wrist, checker, cfg_back)
        if layout is None:
            return {"move": move_name, "face": face_name, "planned": False, "error": "no ready layout"}

    robot = _make_detailed_robot(directory, cfg, slab_kind="mix", friction=friction, fingers=fcfg["fingers"])
    ready = np.asarray(layout["ready"], float)
    pi.place_slab(robot, cfg, move_spec["along_cm"], move_spec["across_cm"], move_spec["yaw_deg"],
                  mode=move_spec["start_mode"], arm_pose=ready)
    before = pi.measure_slab(robot, cfg)

    # Compute sweep in slab_policy tray-block frame from settled slab near face
    near_face_y = sp.TARGET[1] + before["across_cm"] / 100.0 - sp.SLAB[1]
    y0 = near_face_y - 0.04
    height_above = 0.03 + float(fcfg.get("z_offset", 0.0))
    sweep = (move_spec["x"], y0, height_above, float(np.pi / 2), move_spec["length"])

    rng = np.random.default_rng(0)
    planned_ok = False
    covered_cm = 0.0
    aborts = 0
    stopped_reason = None
    peaks = {k: 0.0 for k in (*FINGER_GROUPS, "hand_base", "wrist_arm", "total_robot")}

    if move_spec.get("top_press_slide"):
        if fcfg["mode"] != "press_default":
            return {
                "move": move_name, "face": face_name, "planned": False,
                "req_len_cm": round(move_spec["length"] * 100.0, 1), "covered_cm": 0.0,
                "aborts": 1, "stopped": "skip: top_press_slide tests top-down faces only",
                "seated": before["seated"], "before_outcome": before["outcome"],
                "after_outcome": before["outcome"], "after_max_edge_cm": before["max_edge_cm"],
                "delta_along_cm": 0.0, "delta_across_cm": 0.0, "delta_yaw_deg": 0.0, "moved_cm": 0.0,
                "peaks": {k: 0.0 for k in (*FINGER_GROUPS, "hand_base", "wrist_arm", "total_robot")},
                "max_finger_n": 0.0,
            }
        player = g.Player(robot, body, speed=cfg.speed)
        player.home = ready.copy()
        player.target = ready.copy()
        player.trail = [ready.copy()]
        player.weight = 1.0
        robot.reset_peaks(True)
        try:
            covered_cm, stopped_reason = _run_top_press_slide(
                player, body, checker, cfg, layout, near_face_y,
                length=move_spec["length"], press_force=22.0, push_force=30.0,
            )
            planned_ok = True
        except g.Abort as exc:
            aborts += 1
            stopped_reason = f"top_slide: {exc}"
        peaks = {k: round(float(v), 1) for k, v in robot.peaks.items()}
        robot.reset_peaks(False)
        for _ in range(200):
            mujoco.mj_step(robot.model, robot.data)
    else:
        try:
            planned = _plan_face_sweep(body, checker, cfg, layout, sweep, face_name, move_spec["bimanual"], rng)
            planned_ok = True
            covered_cm = round(100.0 * planned["covered"], 1)
        except g.Abort as exc:
            aborts += 1
            stopped_reason = f"plan: {exc}"
            planned = None

        if planned is not None:
            player = g.Player(robot, body, speed=cfg.speed)
            player.home = ready.copy()
            player.target = ready.copy()
            player.trail = [ready.copy()]
            player.weight = 1.0
            robot.reset_peaks(True)
            try:
                res = press.run_sweep(player, body, cfg, planned)
                covered_cm = res.get("covered_cm", covered_cm)
                stopped_reason = res.get("stopped")
            except g.Abort as exc:
                aborts += 1
                stopped_reason = f"exec: {exc}"
            peaks = {k: round(float(v), 1) for k, v in robot.peaks.items()}
            robot.reset_peaks(False)
            for _ in range(200):
                mujoco.mj_step(robot.model, robot.data)

    after = pi.measure_slab(robot, cfg)
    d_along = round(after["along_cm"] - before["along_cm"], 1)
    d_across = round(after["across_cm"] - before["across_cm"], 1)
    d_yaw = round(after["yaw_deg"] - before["yaw_deg"], 1)
    moved_cm = round(float(np.hypot(d_along, d_across)), 1)
    max_finger = max(peaks[fg] for fg in FINGER_GROUPS)

    return {
        "move": move_name,
        "face": face_name,
        "planned": planned_ok,
        "req_len_cm": round(move_spec["length"] * 100.0, 1),
        "covered_cm": covered_cm,
        "aborts": aborts,
        "stopped": stopped_reason,
        "seated": after["seated"],
        "before_outcome": before["outcome"],
        "after_outcome": after["outcome"],
        "after_max_edge_cm": after["max_edge_cm"],
        "delta_along_cm": d_along,
        "delta_across_cm": d_across,
        "delta_yaw_deg": d_yaw,
        "moved_cm": moved_cm,
        "peaks": peaks,
        "max_finger_n": round(max_finger, 1),
    }


MOVES = {
    "square_0deg": {
        "desc": "2-hand squaring push 10 cm (near-edge-up, across=-3 cm, yaw=0 deg)",
        "start_mode": "on_rails",
        "along_cm": 0.0, "across_cm": -3.0, "yaw_deg": 0.0,
        "x": 0.25, "length": 0.10, "bimanual": True,
    },
    "square_2deg": {
        "desc": "2-hand squaring push 10 cm (near-edge-up, across=-3 cm, yaw=+2 deg)",
        "start_mode": "on_rails",
        "along_cm": 0.0, "across_cm": -3.0, "yaw_deg": 2.0,
        "x": 0.25, "length": 0.10, "bimanual": True,
    },
    "single_push_16cm": {
        "desc": "1-hand side push 16 cm (on rails, across=-8 cm, yaw=0 deg)",
        "start_mode": "on_rails",
        "along_cm": 0.0, "across_cm": -8.0, "yaw_deg": 0.0,
        "x": 0.25, "length": 0.16, "bimanual": False,
    },
    "single_diag_16cm": {
        "desc": "1-hand side push 16 cm (on rails, diagonal across=-6 cm, yaw=+10 deg)",
        "start_mode": "on_rails",
        "along_cm": 4.0, "across_cm": -6.0, "yaw_deg": 10.0,
        "x": 0.25, "length": 0.16, "bimanual": False,
    },
    "top_press_slide_0": {
        "desc": "Human-style 2-hand flat-palm press down-and-away on top (near-edge-up, across=-3 cm, yaw=0 deg)",
        "start_mode": "on_rails",
        "along_cm": 0.0, "across_cm": -3.0, "yaw_deg": 0.0,
        "x": 0.25, "length": 0.10, "bimanual": True, "top_press_slide": True,
    },
    "top_press_slide_2": {
        "desc": "Human-style 2-hand flat-palm press down-and-away on top (near-edge-up, across=-3 cm, yaw=+2 deg)",
        "start_mode": "on_rails",
        "along_cm": 0.0, "across_cm": -3.0, "yaw_deg": 2.0,
        "x": 0.25, "length": 0.10, "bimanual": True, "top_press_slide": True,
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-dir", default="../ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq")
    parser.add_argument("--friction", type=float, default=1.3)
    parser.add_argument("--sweep-approach", type=float, default=0.22)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--moves", nargs="+", choices=tuple(MOVES), default=list(MOVES))
    parser.add_argument("--faces", nargs="+", choices=tuple(FACE_CONFIGS), default=list(FACE_CONFIGS))
    parser.add_argument("--out", type=Path, default=REPO / "runs/press_in/hand_faces_mix_1.3.json")
    args = parser.parse_args()

    jobs = [
        (args.model_dir, mname, MOVES[mname], fname, args.friction, args.sweep_approach)
        for mname in args.moves
        for fname in args.faces
    ]
    t0 = time.perf_counter()
    workers = min(args.workers, 8, len(jobs))
    print(f"Hand-face comparison: {len(jobs)} trials (4 moves x 4 faces), mu={args.friction}, "
          f"approach={args.sweep_approach}m, workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_eval_worker, jobs))
    dt = time.perf_counter() - t0

    print(f"\nDone in {dt:.1f}s\n")
    print(f"{'move':16s} {'face':17s} | {'plan':4s} {'cov':>4s} {'seat':4s} {'d_acr':>5s} {'maxH':>5s} {'abrt':>4s} | "
          f"{'thmb':>5s} {'indx':>5s} {'midd':>5s} {'ring':>5s} {'pnky':>5s} | {'base':>5s} {'wrst':>5s} {'stop'}")
    for r in results:
        p = r.get("peaks", {})
        print(f"{r['move']:16s} {r['face']:17s} | {'YES' if r['planned'] else 'NO':4s} "
              f"{r.get('covered_cm', 0):4.1f} {'YES' if r.get('seated') else 'no':4s} "
              f"{r.get('delta_across_cm', 0):+5.1f} {r.get('after_max_edge_cm', 99):+5.1f} {r.get('aborts', 0):4d} | "
              f"{p.get('thumb', 0):5.1f} {p.get('index', 0):5.1f} {p.get('middle', 0):5.1f} "
              f"{p.get('ring', 0):5.1f} {p.get('pinky', 0):5.1f} | "
              f"{p.get('hand_base', 0):5.1f} {p.get('wrist_arm', 0):5.1f} {r.get('stopped') or ''}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "friction": args.friction,
        "sweep_approach": args.sweep_approach,
        "elapsed_s": round(dt, 1),
        "moves": MOVES,
        "faces": FACE_CONFIGS,
        "results": results,
    }, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
