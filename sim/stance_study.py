"""Full-G1 stance reachability study (G1) and stance-switch end-to-end evaluator (G2).

Evaluates which G1 standing positions reach the insulation slab ends (+-55 cm) and the second
tray (Scenario 2), tests full-G1 end-press seating on `along in {2, 3, 4} cm` starts from the
best sidestep and from a tray-end stance, and runs end-to-end alignment + stance-switch seating.

Subcommands:
    reach           G1a: collision-checked IK reachability for front centered, sidesteps
                    (+-20/30/40 cm at standoff 0.20 m), tray-end stances (Tray 1 / gap / Tray 2),
                    and far-side Tray 2 reference.
    end-press-map   G1b: full-G1 seating map on along in {2, 3, 4} cm x across x yaw comparing
                    front-only, front + sidestep end press, sidestep-first, and tray-end press.
    e2e-stance      G2: full-G1 E2E (same seed=200 capped starts as sim/press_in.py e2e) with
                    front stance alignment + sidestep end tuck (+ optional tray-end push for
                    large >4 cm along errors).

Example:
    uv run --python 3.12 --with mujoco==3.2.7 --with "numpy>=1.26,<3" --with pillow -- \\
        python -m sim.stance_study reach --workers 8
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sim.press_in import (
    DIMS,
    SEGMENTS,
    SEATED_TOL_CM,
    _make_robot,
    _run_preplanned_passes,
    decide_any,
    load_any_policy,
    plan_dual_independent_sweep,
    preplan_press_specs,
    quat_mul,
    sample_capped_starts,
)
import slab_policy as sp


# ---- Tray-frame coordinate helpers (general for any cfg.standoff, cfg.shift, cfg.yaw_deg)

def _rot2(yaw_rad):
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    return np.array([[c, -s], [s, c]], float)


def tray_local_to_world(cfg, x_local, y_local, height_above_rim):
    """Map tray-block local (x_local, y_local, z_rel_rim) into robot world frame.

    Tray-block local frame (matching add_press_in_scene / press.TrayScene):
      x_local = 0 at Tray 1 outer near face, +x_local toward Tray 2:
        Tray 1 inner cavity: x_local in [0.05, 0.5675], center 0.30875
        Gap:                 x_local in [0.6175, 0.6675], center 0.6425
        Tray 2 inner cavity: x_local in [0.7175, 1.2350], center 0.97625
      y_local = 0 at tray length midpoint, +y_local toward Tray 1 left end:
        Inner cavity:        y_local in [-0.605, +0.605]
        Outer ends:          y_local in [-0.655, +0.655]
        Note: slab_policy `along_m` = -y_local (so +along is right end, y_local = -0.55..-0.60).
    """
    yaw = np.radians(cfg.yaw_deg)
    xy = np.array([cfg.standoff, cfg.shift], float) + _rot2(yaw) @ np.array([x_local, y_local], float)
    return np.array([xy[0], xy[1], cfg.rim_height + height_above_rim + cfg.height_offset], float)


def make_stance_cfg(model_dir, standoff=0.20, shift=0.0, yaw_deg=0.0,
                    inward=0.06, overpress=0.02, segments=(0.12, 0.30, -0.12, -0.30)):
    import press
    cfg = press.parse([
        "sweep", "--model-dir", model_dir,
        "--standoff", str(standoff),
        "--shift", str(shift),
        "--yaw-deg", str(yaw_deg),
        "--inward", str(inward),
        "--overpress", str(overpress),
    ])
    cfg.segments = list(segments)
    return cfg


def stance_params(name, standoff=0.20):
    """Return (standoff_x, shift_y, yaw_deg) for named stances.

    Front stances (yaw=0):
      sidestep_cm > 0 means robot steps RIGHT along Tray 1, so tray shifts LEFT (+shift_y),
      bringing the tray's right end (slab_along = +55 cm, y_local = -0.55) closer to the robot.
    Tray-end stances (yaw=-90 at right end y_local=-0.655; yaw=+90 at left end y_local=+0.655):
      standoff from the end rail outer face is `standoff` (default 0.20 m).
    """
    half_l = DIMS["outer_length"] / 2.0  # 0.655 m
    w = DIMS["outer_width"]              # 0.6175 m
    gap = 0.05
    t1_mid = w / 2.0                     # 0.30875 m
    gap_mid = w + gap / 2.0              # 0.6425 m
    t2_mid = w + gap + w / 2.0           # 0.97625 m
    total_w = 2 * w + gap                # 1.285 m

    if name.startswith("front_"):
        s_cm = float(name.split("_", 1)[1])
        return standoff, s_cm / 100.0, 0.0
    if name == "end_right_tray1":
        return standoff + half_l, t1_mid, -90.0
    if name == "end_right_gap":
        return standoff + half_l, gap_mid, -90.0
    if name == "end_right_tray2":
        return standoff + half_l, t2_mid, -90.0
    if name == "end_left_tray1":
        return standoff + half_l, -t1_mid, +90.0
    if name == "far_tray2_center":
        return standoff + total_w, 0.0, 180.0
    raise ValueError(f"Unknown stance: {name}")


# ---- Frame-aware slab placement, measurement, and exact deformable state transfer

def place_slab_in_frame(robot, cfg, along_cm, across_cm, yaw_deg, mode="on_rails",
                        settle_steps=350, arm_pose=None):
    """Reset robot to `arm_pose` and settle slab on Tray 1 in any stance frame (cfg.yaw_deg)."""
    import g1_arms as g

    pose_arm = g.PARK if arm_pose is None else np.asarray(arm_pose, float)
    robot.reset_arm_pose(pose_arm)

    tray_yaw = np.radians(cfg.yaw_deg)
    t1_local = np.array([DIMS["outer_width"] / 2.0 + across_cm / 100.0, -along_cm / 100.0], float)
    slab_xy = np.array([cfg.standoff, cfg.shift], float) + _rot2(tray_yaw) @ t1_local

    slab_q = robot.model.joint("slab_free").qposadr[0]
    depth = DIMS["cavity_depth"]
    inner_w = DIMS["inner_width"]

    yaw_world = tray_yaw + np.pi / 2.0 + np.radians(yaw_deg)
    q_yaw = np.array([np.cos(yaw_world / 2.0), 0.0, 0.0, np.sin(yaw_world / 2.0)], float)
    if mode == "on_rails":
        z = cfg.rim_height + depth / 2.0 + 0.012
        quat = q_yaw
    elif mode == "near_edge_up":
        tilt = float(np.arcsin(min(0.95, (depth + 0.008) / inner_w)))
        q_roll = np.array([np.cos(tilt / 2.0), np.sin(tilt / 2.0), 0.0, 0.0], float)
        quat = quat_mul(q_yaw, q_roll)
        z = cfg.rim_height - depth / 2.0 + (depth / 2.0) * np.cos(tilt) + (depth / 2.0) + 0.008
    else:
        raise ValueError(f"Unknown mode: {mode}")

    robot.data.qpos[slab_q:slab_q + 7] = (*slab_xy, z, *quat)
    mujoco.mj_forward(robot.model, robot.data)
    for _ in range(settle_steps):
        q, dq = robot.state()
        robot.data.qfrc_applied[robot.dadr] = np.clip(g.KP * (pose_arm - q) - g.KD * dq, -robot.limit, robot.limit)
        mujoco.mj_step(robot.model, robot.data)


def transfer_slab_state(src_robot, src_cfg, dst_robot, dst_cfg, dst_arm_pose, settle_steps=60):
    """Transfer the exact deformed slab state (freejoint + all internal joints) across a stance switch."""
    import g1_arms as g

    dst_arm = np.asarray(dst_arm_pose, float)
    dst_robot.reset_arm_pose(dst_arm)

    sq = src_robot.model.joint("slab_free").qposadr[0]
    dq_adr = dst_robot.model.joint("slab_free").qposadr[0]
    n_slab_q = src_robot.model.nq - sq
    assert (dst_robot.model.nq - dq_adr) == n_slab_q, "Slab DoF mismatch between stance scenes"

    # Copy all internal slab hinge/slide joints verbatim
    dst_robot.data.qpos[dq_adr + 7:] = src_robot.data.qpos[sq + 7:]

    # Rigidly transform slab_free (pos, quat) from src_cfg tray frame into dst_cfg tray frame
    p1 = src_robot.data.qpos[sq:sq + 3].copy()
    q1 = src_robot.data.qpos[sq + 3:sq + 7].copy()

    yaw1 = np.radians(src_cfg.yaw_deg)
    yaw2 = np.radians(dst_cfg.yaw_deg)
    dyaw = yaw2 - yaw1
    pos1 = np.array([src_cfg.standoff, src_cfg.shift], float)
    pos2 = np.array([dst_cfg.standoff, dst_cfg.shift], float)

    p_local = _rot2(-yaw1) @ (p1[:2] - pos1)
    p2_xy = pos2 + _rot2(yaw2) @ p_local
    p2 = np.array([p2_xy[0], p2_xy[1], p1[2]], float)
    q_dz = np.array([np.cos(dyaw / 2.0), 0.0, 0.0, np.sin(dyaw / 2.0)], float)
    q2 = quat_mul(q_dz, q1)
    q2 /= np.linalg.norm(q2)

    dst_robot.data.qpos[dq_adr:dq_adr + 3] = p2
    dst_robot.data.qpos[dq_adr + 3:dq_adr + 7] = q2
    dst_robot.data.qvel[:] = 0.0
    mujoco.mj_forward(dst_robot.model, dst_robot.data)

    for _ in range(settle_steps):
        q, dq = dst_robot.state()
        dst_robot.data.qfrc_applied[dst_robot.dadr] = np.clip(
            g.KP * (dst_arm - q) - g.KD * dq, -dst_robot.limit, dst_robot.limit
        )
        mujoco.mj_step(dst_robot.model, dst_robot.data)


def measure_slab_in_frame(robot, cfg):
    """Measure slab pose (along/across/yaw in Tray 1 frame) and edge heights in any stance."""
    tray_yaw = np.radians(cfg.yaw_deg)
    rot_inv = _rot2(-tray_yaw)
    origin = np.array([cfg.standoff, cfg.shift], float)
    t1_center_local = np.array([DIMS["outer_width"] / 2.0, 0.0], float)

    seated_bottom_z = cfg.rim_height - DIMS["cavity_depth"]
    seated_center_z = cfg.rim_height - DIMS["cavity_depth"] / 2.0

    slab_id = robot.model.body("slab").id
    pos_local = rot_inv @ (robot.data.xpos[slab_id][:2] - origin) - t1_center_local
    rot = robot.data.xmat[slab_id].reshape(3, 3)
    world_yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    along_m, across_m = float(-pos_local[1]), float(pos_local[0])
    yaw_rad = float(sp.wrap(world_yaw - tray_yaw - np.pi / 2.0))

    lane_z = {0: [], 2: []}
    lane_x_local = {0: [], 2: []}
    lane_y_local = {0: [], 2: []}
    for i in range(SEGMENTS):
        for lane in (0, 2):
            gid = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, f"base_{i}_{lane}")
            if gid < 0:
                continue
            half = robot.model.geom_size[gid]
            gpos = robot.data.geom_xpos[gid]
            gmat = robot.data.geom_xmat[gid].reshape(3, 3)
            sy = -1.0 if lane == 0 else 1.0
            for sx in (-1.0, 1.0):
                pt = gpos + gmat @ np.array([sx * half[0], sy * half[1], -half[2]])
                pt_l = rot_inv @ (pt[:2] - origin)
                lane_z[lane].append((pt[2] - seated_bottom_z) * 100.0)
                lane_x_local[lane].append(pt_l[0])
                lane_y_local[lane].append(pt_l[1])

    if np.mean(lane_x_local[2]) <= np.mean(lane_x_local[0]):
        near_h, far_h = np.asarray(lane_z[2]), np.asarray(lane_z[0])
        near_y, far_y = np.asarray(lane_y_local[2]), np.asarray(lane_y_local[0])
    else:
        near_h, far_h = np.asarray(lane_z[0]), np.asarray(lane_z[2])
        near_y, far_y = np.asarray(lane_y_local[0]), np.asarray(lane_y_local[2])

    all_h = np.concatenate([near_h, far_h])
    all_y = np.concatenate([near_y, far_y])
    max_edge_cm = float(all_h.max())
    min_edge_cm = float(all_h.min())
    near_max_cm, near_min_cm = float(near_h.max()), float(near_h.min())
    far_max_cm, far_min_cm = float(far_h.max()), float(far_h.min())
    center_z_cm = (float(robot.data.xpos[slab_id][2]) - seated_center_z) * 100.0

    # Right end (y_local < -0.45, slab +along end) vs left end (y_local > +0.45, slab -along end)
    right_mask = all_y < -0.42
    left_mask = all_y > +0.42
    right_end_max = float(all_h[right_mask].max()) if np.any(right_mask) else float(max(near_h[:2].max(), far_h[:2].max()))
    left_end_max = float(all_h[left_mask].max()) if np.any(left_mask) else float(max(near_h[-2:].max(), far_h[-2:].max()))
    mid_mask = np.abs(all_y) <= 0.35
    mid_max = float(all_h[mid_mask].max()) if np.any(mid_mask) else float(max(near_h[6:20].max(), far_h[6:20].max()))

    off = (min_edge_cm < -8.0) or (abs(along_m) > 0.65) or (abs(across_m) > 0.55)
    in_cavity = (not off) and (abs(along_m) < 0.12) and (abs(across_m) < 0.12) and (min_edge_cm > -3.0)
    seated = bool(in_cavity and max_edge_cm <= SEATED_TOL_CM)

    if off:
        outcome = "off"
    elif seated:
        outcome = "seated"
    elif in_cavity and far_max_cm <= 3.0 and near_min_cm >= 4.0:
        outcome = "near edge up"
    elif in_cavity and near_max_cm <= 3.0 and far_min_cm >= 4.0:
        outcome = "far edge up"
    elif in_cavity and mid_max <= 2.5 and max(right_end_max, left_end_max) > 2.5:
        outcome = "in, one end up"
    else:
        outcome = "on top"

    return {
        "seated": seated,
        "outcome": outcome,
        "along_cm": round(along_m * 100.0, 2),
        "across_cm": round(across_m * 100.0, 2),
        "yaw_deg": round(float(np.degrees(yaw_rad)), 2),
        "max_edge_cm": round(max_edge_cm, 2),
        "near_max_cm": round(near_max_cm, 2),
        "far_max_cm": round(far_max_cm, 2),
        "mid_max_cm": round(mid_max, 2),
        "right_end_max_cm": round(right_end_max, 2),
        "left_end_max_cm": round(left_end_max, 2),
        "end_max_cm": round(max(right_end_max, left_end_max), 2),
        "center_z_cm": round(center_z_cm, 2),
    }


# ---- General IK planner for arbitrary world points (used by G1a reachability + G1b/G2 presses & pushes)

def _solve_world_candidates(body, checker, cfg, side, target_xyz, base, reference, rng,
                            starts=16, twist=0.0, use_heading=True):
    """Return collision-free poses reaching `target_xyz`, best first (matches press.candidates)."""
    import g1_arms as g
    import press

    # Fast geometric reject: G1 arm cannot reach >0.88 m from shoulder origin (~0.0, +-0.18, 1.05)
    sh = np.array([0.0, 0.18 if side == "left" else -0.18, 1.05], float)
    if float(np.linalg.norm(np.asarray(target_xyz, float) - sh)) > 0.88:
        return []

    arm = g.SIDES[side]
    band = np.radians(cfg.fingers_up_deg)
    found = []
    heading = (1.0, 0.0) if use_heading else None
    for attempt in range(starts + 1):
        seed = np.array(base, float)
        seed[arm] = reference[arm] + (0.0 if attempt == 0 else rng.normal(0.0, 0.5, 7))
        seed = body.clamp(seed)
        pose, err, viol = body.solve(
            side, target_xyz, seed, fingers_up=band, bank=np.radians(8),
            heading=heading, waist_yaw=twist, posture=seed, iterations=120
        )
        if err > press.REACHED or viol > 0.02 or not checker.clear(pose):
            continue
        _, wrist_z, pt_z = body.arm_points(side, pose)
        margin = np.minimum(pose - body.lower, body.upper - pose)[arm].min()
        score = (-np.abs(pose[arm] - reference[arm]).mean() + min(margin, 0.3) + 5.0 * min(wrist_z - pt_z, 0.06))
        found.append((score, pose))
    return [pose for _, pose in sorted(found, key=lambda item: -item[0])]


def _solve_world_point(body, checker, cfg, side, target_xyz, base, reference, rng,
                       starts=8, twist=0.0, use_heading=False):
    cands = _solve_world_candidates(body, checker, cfg, side, target_xyz, base, reference, rng,
                                    starts=starts, twist=twist, use_heading=use_heading)
    return cands[0] if cands else None


def _plan_world_column(body, checker, cfg, side, xy_world, z_low, z_high, others, reference, rng,
                       twist=0.0, starts=16):
    """Find deepest collision-free vertical press column at world (x, y) from z_low..z_high.

    Matches press.plan's `column` + `climb`: enforces heading=(1,0) at the bottom press pose,
    tries top 5 ranked candidates, and lets heading float while climbing up to approach height.
    """
    import press

    sh = np.array([0.0, 0.18 if side == "left" else -0.18, 1.05], float)
    if float(np.linalg.norm(np.array([xy_world[0], xy_world[1], 0.5 * (z_low + z_high)]) - sh)) > 0.85:
        return None
    if not _solve_world_candidates(body, checker, cfg, side, np.array([xy_world[0], xy_world[1], z_high], float),
                                   others, reference, rng, starts=8, twist=twist, use_heading=False):
        return None

    band = np.radians(cfg.fingers_up_deg)
    for z in np.arange(z_low, z_high - 0.04, 0.01):
        target = np.array([xy_world[0], xy_world[1], z], float)
        cands = _solve_world_candidates(body, checker, cfg, side, target, others, reference, rng,
                                        starts=starts, twist=twist, use_heading=True)
        for pose in cands[:5]:
            up = []
            q = pose
            ok = True
            for zh in np.arange(z + 0.01, z_high + 1e-9, 0.01):
                q, err, viol = body.solve(
                    side, np.array([xy_world[0], xy_world[1], zh], float), q,
                    fingers_up=band, bank=np.radians(8), waist_yaw=twist, posture=q, iterations=60
                )
                if err > press.REACHED or viol > 0.02 or not checker.clear(q):
                    ok = False
                    break
                up.append(q)
            if ok and up:
                return pose, up, float(z)
    return None


def plan_custom_press_points(model_dir, cfg, local_points, overpress=0.02, approach=0.15,
                             twist_deg=0.0, use_hand=False):
    """Plan a press pass at arbitrary tray-block local (x_local, y_local) points in any stance!

    Works for both front sidesteps (yaw=0) and tray-end stances (yaw=+-90).
    Uses ARM_FOLD for the idle arm while solving ready poses so asymmetric sidesteps (e.g. +40 cm)
    never fail due to the unmoved opposite arm grazing the end rail.
    """
    import g1_arms as g
    import press

    directory = g.model_directory(model_dir)
    body = g.Body(directory, cfg.face, along=cfg.sweep_contact if use_hand else None)
    checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    rng = np.random.default_rng(0)

    base = press.both_arms(press.ARM_FRONT[cfg.face])
    base[2] = np.radians(cfg.lean_deg)
    fold = press.both_arms(press.ARM_FOLD)
    fold[2] = np.radians(cfg.lean_deg)
    z_low_ref = cfg.rim_height - overpress
    z_high = cfg.rim_height + approach

    # Solve each arm's ready pose with the other arm safely out of the way in ARM_FOLD, then combine
    ready = fold.copy()
    reference = base.copy()
    for side, sign in (("left", 1), ("right", -1)):
        like = base if side == "left" else g.mirrored(reference)
        found = None
        for r_along, z_lo in ((cfg.ready_along, z_low_ref), (0.20, z_low_ref),
                              (cfg.ready_along, cfg.rim_height + 0.04)):
            xy_ready = np.array([0.20 + DIMS["rim_width"] + 0.06, sign * r_along], float)
            found = _plan_world_column(body, checker, cfg, side, xy_ready, z_lo, z_high, ready, like, rng, twist=0.0)
            if found:
                break
        if not found:
            return None
        reference[g.SIDES[side]] = found[0][g.SIDES[side]]
        ready[g.SIDES[side]] = found[1][-1][g.SIDES[side]]
    if not checker.clear(ready):
        return None

    segments = []
    twist_rad = float(np.radians(twist_deg))
    for idx, (xl, yl) in enumerate(local_points):
        pt = tray_local_to_world(cfg, xl, yl, 0.0)
        side = "left" if pt[1] >= 0.0 else "right"
        twist = twist_rad if (side == "left" and twist_rad > 0) else (-twist_rad if (side == "right" and twist_rad > 0) else 0.0)
        # Try 0 twist first, then requested twist if needed
        found = _plan_world_column(body, checker, cfg, side, pt[:2], z_low_ref, z_high, ready, reference, rng, twist=0.0)
        if not found and twist_rad > 0:
            found = _plan_world_column(body, checker, cfg, side, pt[:2], z_low_ref, z_high, ready, reference, rng, twist=twist)
        entry = {
            "along": float(-yl),  # slab_policy along_m for readability
            "x_local": float(xl),
            "y_local": float(yl),
            "side": side,
            "ok": False,
            "bottom": approach,
            "capacity": 0.0,
        }
        if found:
            pose, up, z_bot = found
            arm = g.SIDES[side]
            q_app = ready.copy()
            q_app[arm] = up[-1][arm]
            if twist_rad > 0 and abs(up[-1][0]) > 1e-4:
                q_app[0] = up[-1][0]
            there = checker.route(ready, q_app)
            if there is not None:
                down = []
                for q in up[-2::-1] + [pose]:
                    dq = ready.copy()
                    dq[arm] = q[arm]
                    dq[0] = q[0]
                    down.append(dq)
                entry.update(
                    ok=True,
                    there=there,
                    back=there[-2::-1] + [ready],
                    bottom=float(z_bot - cfg.rim_height),
                    down=down,
                    capacity=float(body.press_capacity(side, pose)),
                )
        segments.append(entry)
    return {"transit": [ready], "ready": ready, "segments": segments}


def plan_world_linear_push(model_dir, cfg, start_world_xy, end_world_xy, height_above_rim,
                           approach=0.18, side="auto", use_hand=False, twist_deg=0.0):
    """Plan a straight-line horizontal push in robot world coords (e.g. tray-end inward push)."""
    import g1_arms as g
    import press

    directory = g.model_directory(model_dir)
    body = g.Body(directory, cfg.face, along=cfg.sweep_contact if use_hand else None)
    checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    rng = np.random.default_rng(0)

    base = press.both_arms(press.ARM_FRONT[cfg.face])
    base[2] = np.radians(cfg.lean_deg)
    fold = press.both_arms(press.ARM_FOLD)
    fold[2] = np.radians(cfg.lean_deg)
    z_low_ref = cfg.rim_height + 0.04
    z_high = cfg.rim_height + approach

    ready = fold.copy()
    reference = base.copy()
    for s, sign in (("left", 1), ("right", -1)):
        like = base if s == "left" else g.mirrored(reference)
        xy_ready = np.array([0.20 + DIMS["rim_width"] + 0.06, sign * cfg.ready_along], float)
        found = _plan_world_column(body, checker, cfg, s, xy_ready, z_low_ref, z_high, ready, like, rng, twist=0.0)
        if not found:
            return None
        reference[g.SIDES[s]] = found[0][g.SIDES[s]]
        ready[g.SIDES[s]] = found[1][-1][g.SIDES[s]]

    s_xy = np.asarray(start_world_xy, float)
    e_xy = np.asarray(end_world_xy, float)
    if side == "auto":
        side = "left" if (s_xy[1] + e_xy[1]) >= 0.0 else "right"
    arm = g.SIDES[side]
    z_push = cfg.rim_height + height_above_rim
    band = np.radians(cfg.fingers_up_deg)
    twist = float(np.radians(twist_deg)) * (1.0 if side == "left" else -1.0)

    # Solve start hover -> descent -> push line -> lift -> ready
    q_start = _solve_world_point(body, checker, cfg, side, np.array([s_xy[0], s_xy[1], z_push]),
                                 ready, reference, rng, starts=16, twist=twist)
    if q_start is None:
        return None
    q_hover = _solve_world_point(body, checker, cfg, side, np.array([s_xy[0], s_xy[1], z_high]),
                                 ready, q_start, rng, starts=8, twist=twist)
    if q_hover is None:
        return None
    enter_route = checker.route(ready, q_hover)
    if enter_route is None:
        return None
    # Descent from hover to push height
    down = []
    q = q_hover.copy()
    for z in np.linspace(z_high, z_push, max(3, int(np.ceil((z_high - z_push) / 0.02)) + 1))[1:]:
        q, err, viol = body.solve(side, np.array([s_xy[0], s_xy[1], z]), q,
                                  fingers_up=band, bank=np.radians(8), waist_yaw=twist, posture=q, iterations=60)
        if err > press.REACHED or viol > 0.02 or not checker.clear(q):
            return None
        down.append(q)

    # Push line
    dist = float(np.linalg.norm(e_xy - s_xy))
    n_steps = max(2, int(np.ceil(dist / 0.015)))
    along = []
    covered = 0.0
    for i in range(1, n_steps + 1):
        t = i / n_steps
        xy = s_xy + t * (e_xy - s_xy)
        qn, err, viol = body.solve(side, np.array([xy[0], xy[1], z_push]), q,
                                   fingers_up=band, bank=np.radians(8), waist_yaw=twist, posture=q, iterations=60)
        if err > press.REACHED or viol > 0.02 or not checker.clear(qn):
            break
        q = qn
        along.append(q)
        covered = t * dist
    if not along:
        return None

    # Lift straight up from end of push (or back off 3 cm then lift)
    q_end_up = _solve_world_point(body, checker, cfg, side, np.array([s_xy[0] + (covered / dist) * (e_xy[0] - s_xy[0]),
                                                                      s_xy[1] + (covered / dist) * (e_xy[1] - s_xy[1]),
                                                                      z_high]),
                                  ready, q, rng, starts=8, twist=twist)
    leave_route = checker.route(q_end_up, ready) if q_end_up is not None else None
    if q_end_up is None or leave_route is None:
        leave = list(reversed(along[:-1])) + list(reversed(down)) + list(reversed(enter_route[:-1])) + [ready]
    else:
        leave = [q_end_up] + leave_route

    direction = (e_xy - s_xy) / max(1e-6, dist)
    return {
        "ready": ready,
        "side": side,
        "enter": enter_route + down,
        "along": along,
        "leave": leave,
        "covered": float(covered),
        "direction": np.array([direction[0], direction[1], 0.0], float),
    }


# ---- Subcommand 1: G1a Reachability Study

def _reach_front_worker(job):
    import g1_arms as g
    import press

    model_dir, stance_name, standoff = job
    sx, sy, yaw_deg = stance_params(stance_name, standoff=standoff)
    cfg = make_stance_cfg(model_dir, standoff=sx, shift=sy, yaw_deg=yaw_deg)
    directory = g.model_directory(model_dir)
    scene = press.TrayScene(directory, cfg)
    checker = press.Checker(scene, cfg)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)
    rng = np.random.default_rng(0)

    # 1) Press reach along Tray 1 near edge (inward=0.06, wrist_underside, twist=0)
    along_grid_cm = sorted(set(list(range(-60, 65, 5)) + [-12, 12]))
    near_pts = [(DIMS["rim_width"] + 0.06, -a / 100.0) for a in along_grid_cm]
    layout_w = plan_custom_press_points(model_dir, cfg, near_pts, overpress=0.02, approach=0.15, twist_deg=0.0, use_hand=False)
    press_reach = {}
    if layout_w is not None:
        for a_cm, seg in zip(along_grid_cm, layout_w["segments"]):
            press_reach[a_cm] = {
                "ok": bool(seg["ok"]),
                "side": seg["side"],
                "bottom_cm": round(seg["bottom"] * 100.0, 1) if seg["ok"] else None,
                "capacity_n": round(seg["capacity"], 1) if seg["ok"] else 0.0,
            }
    ok_alongs = [a for a, r in press_reach.items() if r["ok"]]
    deep_alongs = [a for a, r in press_reach.items() if r["ok"] and r["bottom_cm"] <= 0.5]

    # 2) Press reach across width at the closer slab end (along = +55 cm if shift >= 0 else -55 cm)
    target_end_cm = 55 if sy >= 0 else -55
    inward_vals = [0.06, 0.12, 0.18, 0.25, 0.35, 0.45]
    end_inward_pts = [(DIMS["rim_width"] + inv, -target_end_cm / 100.0) for inv in inward_vals]
    layout_inv = plan_custom_press_points(model_dir, cfg, end_inward_pts, overpress=0.02, approach=0.15, twist_deg=0.0, use_hand=False)
    end_inward = {}
    if layout_inv is not None:
        for inv, seg in zip(inward_vals, layout_inv["segments"]):
            end_inward[f"{int(round(inv * 100))}cm"] = {
                "ok": bool(seg["ok"]),
                "bottom_cm": round(seg["bottom"] * 100.0, 1) if seg["ok"] else None,
                "capacity_n": round(seg["capacity"], 1) if seg["ok"] else 0.0,
            }

    # Also use ARM_FOLD as idle base in _reach_front_worker & _reach_end_worker scans
    base = press.both_arms(press.ARM_FOLD)
    base[2] = np.radians(cfg.lean_deg)
    max_x = {}
    for label, body_obj, h_m, twist_d in (
        ("wrist_h03_t0", wrist, 0.03, 0.0),
        ("hand_h03_t0", hand, 0.03, 0.0),
        ("hand_h03_t30", hand, 0.03, 30.0),
        ("hand_h13_t30", hand, 0.13, 30.0),
    ):
        best_xl = 0.0
        misses = 0
        for xl in np.arange(0.05, 1.06, 0.04):
            hit = False
            for y_rel in (0.0, 0.18, -0.18):
                # world point at x_local = xl, robot y = y_rel
                y_local = y_rel - sy if yaw_deg == 0.0 else y_rel
                pt = tray_local_to_world(cfg, float(xl), float(y_local), h_m)
                side = "left" if pt[1] >= 0.0 else "right"
                tw = float(np.radians(twist_d)) * (1.0 if side == "left" else -1.0)
                if _solve_world_point(body_obj, checker, cfg, side, pt, base, base, rng, starts=4, twist=tw) is not None:
                    hit = True
                    break
            if hit:
                best_xl = float(xl)
                misses = 0
            else:
                misses += 1
                if best_xl > 0.0 and misses >= 2:
                    break
        max_x[label] = round(best_xl * 100.0, 1)

    if stance_name == "far_tray2_center":
        total_w = 2 * DIMS["outer_width"] + 0.05
        for label, body_obj, h_m, twist_d in (
            ("wrist_h03_t0", wrist, 0.03, 0.0),
            ("hand_h03_t0", hand, 0.03, 0.0),
            ("hand_h03_t30", hand, 0.03, 30.0),
            ("hand_h13_t30", hand, 0.13, 30.0),
        ):
            best_in, misses = 0.0, 0
            for din in np.arange(0.05, 0.90, 0.04):
                xl = total_w - din
                hit = False
                for y_rel in (0.0, 0.18, -0.18):
                    pt = tray_local_to_world(cfg, float(xl), float(-y_rel), h_m)
                    side = "left" if pt[1] >= 0.0 else "right"
                    tw = float(np.radians(twist_d)) * (1.0 if side == "left" else -1.0)
                    if _solve_world_point(body_obj, checker, cfg, side, pt, base, base, rng, starts=4, twist=tw) is not None:
                        hit = True
                        break
                if hit:
                    best_in, misses = float(din), 0
                else:
                    misses += 1
                    if best_in > 0.0 and misses >= 2:
                        break
            max_x[label] = round(best_in * 100.0, 1)

    print(f"  [done] {stance_name}", flush=True)
    return {
        "stance": stance_name,
        "standoff_m": round(sx, 4),
        "shift_m": round(sy, 4),
        "yaw_deg": yaw_deg,
        "ready_ok": layout_w is not None,
        "press_along_range_cm": [min(ok_alongs), max(ok_alongs)] if ok_alongs else None,
        "press_deep_range_cm": [min(deep_alongs), max(deep_alongs)] if deep_alongs else None,
        "probes_cm": {str(a): press_reach.get(a) for a in (-60, -55, -50, -30, -12, 0, 12, 30, 50, 55, 60)},
        "target_end_cm": target_end_cm,
        "end_inward_reach": end_inward,
        "max_x_local_cm": max_x,
    }


def _reach_end_worker(job):
    import g1_arms as g
    import press

    model_dir, stance_name, standoff = job
    sx, sy, yaw_deg = stance_params(stance_name, standoff=standoff)
    cfg = make_stance_cfg(model_dir, standoff=sx, shift=sy, yaw_deg=yaw_deg)
    directory = g.model_directory(model_dir)
    scene = press.TrayScene(directory, cfg)
    checker = press.Checker(scene, cfg)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)
    rng = np.random.default_rng(0)

    base = press.both_arms(press.ARM_FOLD)
    base[2] = np.radians(cfg.lean_deg)

    # Probe points across Tray 1 width (x_local 0.08..0.54) and Tray 2 width (x_local 0.75..1.21)
    # at depths from right end inner face (y_local = -0.605 + depth)
    depths = [0.00, 0.055, 0.10, 0.20, 0.30, 0.40, 0.50]  # 0.055 -> slab along = +55.0 cm!
    t1_xs = [0.08, 0.19, 0.30875, 0.43, 0.54]
    t2_xs = [0.75, 0.86, 0.97625, 1.09, 1.21]

    # 1) Full-width end press at slab_along = +55 cm (y_local = -0.55) on Tray 1 and Tray 2
    t1_press_pts = [(xl, -0.55) for xl in t1_xs]
    t2_press_pts = [(xl, -0.55) for xl in t2_xs]
    lay_t1 = plan_custom_press_points(model_dir, cfg, t1_press_pts, overpress=0.02, approach=0.15, twist_deg=0.0, use_hand=False)
    lay_t2 = plan_custom_press_points(model_dir, cfg, t2_press_pts, overpress=0.02, approach=0.15, twist_deg=0.0, use_hand=False)

    def summarize_press(lay):
        if lay is None:
            return {"ok_count": 0, "total": 5, "points": []}
        pts = [
            {
                "x_local_cm": round(s["x_local"] * 100.0, 1),
                "ok": bool(s["ok"]),
                "side": s["side"],
                "bottom_cm": round(s["bottom"] * 100.0, 1) if s["ok"] else None,
                "capacity_n": round(s["capacity"], 1) if s["ok"] else 0.0,
            }
            for s in lay["segments"]
        ]
        return {"ok_count": sum(1 for p in pts if p["ok"]), "total": len(pts), "points": pts}

    # 2) Depth reach into Tray 1 and Tray 2 for wrist press (h=0.03, t=0) and hand sweep (h=0.03 & 0.13, t=30)
    def scan_tray(xs, body_obj, h_m, twist_d):
        per_depth = {}
        max_depth_cm = -1.0
        for d in depths:
            yl = -(DIMS["inner_length"] / 2.0) + d
            hits = 0
            for xl in xs:
                pt = tray_local_to_world(cfg, xl, yl, h_m)
                side = "left" if pt[1] >= 0.0 else "right"
                tw = float(np.radians(twist_d)) * (1.0 if side == "left" else -1.0)
                if _solve_world_point(body_obj, checker, cfg, side, pt, base, base, rng, starts=8, twist=tw) is not None:
                    hits += 1
            per_depth[f"{int(round(d * 100))}cm"] = hits
            if hits > 0:
                max_depth_cm = max(max_depth_cm, d * 100.0)
        return {"max_depth_cm": round(max_depth_cm, 1), "hits_of_5_by_depth": per_depth}

    return {
        "stance": stance_name,
        "standoff_m": round(sx, 4),
        "shift_m": round(sy, 4),
        "yaw_deg": yaw_deg,
        "tray1_end55_press": summarize_press(lay_t1),
        "tray2_end55_press": summarize_press(lay_t2),
        "tray1_wrist_h03_t0": scan_tray(t1_xs, wrist, 0.03, 0.0),
        "tray1_hand_h03_t30": scan_tray(t1_xs, hand, 0.03, 30.0),
        "tray1_hand_h13_t30": scan_tray(t1_xs, hand, 0.13, 30.0),
        "tray2_wrist_h03_t0": scan_tray(t2_xs, wrist, 0.03, 0.0),
        "tray2_hand_h03_t30": scan_tray(t2_xs, hand, 0.03, 30.0),
        "tray2_hand_h13_t30": scan_tray(t2_xs, hand, 0.13, 30.0),
    }


def cmd_reach(args):
    t0 = time.perf_counter()
    front_stances = [
        "front_0", "front_+20", "front_+30", "front_+40",
        "front_-20", "front_-30", "front_-40", "far_tray2_center",
    ]
    end_stances = ["end_right_tray1", "end_right_gap", "end_right_tray2"]

    workers = min(args.workers, 8)
    print(f"G1a Stance Reachability: {len(front_stances)} front/side + {len(end_stances)} tray-end stances, "
          f"standoff={args.standoff}m, workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        f_front = pool.map(_reach_front_worker, [(args.model_dir, s, args.standoff) for s in front_stances])
        f_end = pool.map(_reach_end_worker, [(args.model_dir, s, args.standoff) for s in end_stances])
        front_res = list(f_front)
        end_res = list(f_end)

    dt = time.perf_counter() - t0
    print(f"\nDone in {dt:.1f}s\n=== FRONT & SIDESTEP STANCES (Tray 1 press reach, wrist underside, inward=6cm, twist=0) ===")
    print(f"{'stance':17s} {'press_ok_cm':14s} {'deep<=0cm':14s} {'at+55cm':14s} {'at+60cm':14s} "
          f"{'max_x_w0':>8s} {'max_x_h30':>9s} {'max_x_top':>9s}")
    for r in front_res:
        pr = f"{r['press_along_range_cm'][0]:+d}..{r['press_along_range_cm'][1]:+d}" if r["press_along_range_cm"] else "NONE"
        dr = f"{r['press_deep_range_cm'][0]:+d}..{r['press_deep_range_cm'][1]:+d}" if r["press_deep_range_cm"] else "NONE"
        p55 = r["probes_cm"].get("55") if r["shift_m"] >= 0 else r["probes_cm"].get("-55")
        p60 = r["probes_cm"].get("60") if r["shift_m"] >= 0 else r["probes_cm"].get("-60")
        s55 = f"{p55['bottom_cm']:+4.0f}cm/{p55['capacity_n']:.0f}N" if (p55 and p55["ok"]) else "out"
        s60 = f"{p60['bottom_cm']:+4.0f}cm/{p60['capacity_n']:.0f}N" if (p60 and p60["ok"]) else "out"
        mx = r["max_x_local_cm"]
        print(f"{r['stance']:17s} {pr:14s} {dr:14s} {s55:14s} {s60:14s} "
              f"{mx['wrist_h03_t0']:7.1f}cm {mx['hand_h03_t30']:8.1f}cm {mx['hand_h13_t30']:8.1f}cm")
        inw = " ".join(f"{k}:{'ok(' + str(v['bottom_cm']) + ')' if v['ok'] else 'no'}"
                       for k, v in r["end_inward_reach"].items())
        print(f"    inward at end ({r['target_end_cm']:+d}cm): {inw}")

    print("\n  Reference x_local landmarks: Tray1 near_in=5.0cm, Tray1 center=30.9cm, Tray1 far_in=56.8cm, "
          "Tray2 outer=66.8cm, Tray2 near_in=71.8cm, Tray2 center=97.6cm")

    print("\n=== TRAY-END STANCES (standoff=20cm from right short end rail, yaw=-90 deg) ===")
    for r in end_res:
        t1p, t2p = r["tray1_end55_press"], r["tray2_end55_press"]
        print(f"\n{r['stance']} (pos=({r['standoff_m']:.3f},{r['shift_m']:.3f}), yaw={r['yaw_deg']:.0f} deg):")
        print(f"  Tray 1 press at along=+55cm: {t1p['ok_count']}/{t1p['total']} width pts  "
              + " ".join(f"x={p['x_local_cm']:.0f}:{'ok(' + str(p['bottom_cm']) + 'cm)' if p['ok'] else 'no'}" for p in t1p["points"]))
        print(f"  Tray 2 press at along=+55cm: {t2p['ok_count']}/{t2p['total']} width pts  "
              + " ".join(f"x={p['x_local_cm']:.0f}:{'ok(' + str(p['bottom_cm']) + 'cm)' if p['ok'] else 'no'}" for p in t2p["points"]))
        print(f"  Tray 1 depth (cm from end inner): wrist_h03={r['tray1_wrist_h03_t0']['max_depth_cm']:.0f}cm, "
              f"hand_h03_t30={r['tray1_hand_h03_t30']['max_depth_cm']:.0f}cm, "
              f"hand_h13_t30={r['tray1_hand_h13_t30']['max_depth_cm']:.0f}cm  {r['tray1_hand_h13_t30']['hits_of_5_by_depth']}")
        print(f"  Tray 2 depth (cm from end inner): wrist_h03={r['tray2_wrist_h03_t0']['max_depth_cm']:.0f}cm, "
              f"hand_h03_t30={r['tray2_hand_h03_t30']['max_depth_cm']:.0f}cm, "
              f"hand_h13_t30={r['tray2_hand_h13_t30']['max_depth_cm']:.0f}cm  {r['tray2_hand_h13_t30']['hits_of_5_by_depth']}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "command": "reach",
            "standoff": args.standoff,
            "elapsed_s": round(dt, 1),
            "front_stances": front_res,
            "end_stances": end_res,
        }, indent=2))
        print(f"\nSaved -> {args.out}")


# ---- Subcommand 2: G1b End-Press Seating Map on along in {2, 3, 4} cm

_STANCE_ROBOTS = {}


def _get_stance_robot(model_dir, stance_key, cfg, slab_kind, friction, elliptic):
    import g1_arms as g
    rkey = (model_dir, stance_key, slab_kind, friction, elliptic)
    if rkey not in _STANCE_ROBOTS:
        directory = g.model_directory(model_dir)
        _STANCE_ROBOTS[rkey] = (
            g.Body(directory, cfg.face),
            g.Body(directory, cfg.face, along=cfg.sweep_contact),
            _make_robot(directory, cfg, slab_kind=slab_kind, friction=friction, elliptic=elliptic),
        )
    return _STANCE_ROBOTS[rkey]


def _run_custom_press(robot, wrist, cfg, layout, press_force, hold, stop_when_seated=True):
    import g1_arms as g
    import press

    ready = np.asarray(layout["ready"], float)
    player = g.Player(robot, wrist, speed=cfg.speed)
    player.home = ready.copy()
    player.target = ready.copy()
    player.trail = [ready.copy()]
    player.weight = 1.0

    aborts = 0
    peak_est = 0.0
    robot.reset_force_tracker(True)
    if not (stop_when_seated and measure_slab_in_frame(robot, cfg)["seated"]):
        try:
            res = press.run_pass(player, wrist, cfg, layout, pause=lambda _: None,
                                 limit=press_force, hold=hold)
            for r in res:
                if "peak_force_n" in r:
                    peak_est = max(peak_est, float(r["peak_force_n"]))
        except g.Abort:
            aborts += 1
            try:
                player.target = player.robot.state()[0].copy()
                player.move([ready], label="recover")
            except g.Abort:
                pass
    peak_con = float(robot.peak_hand_force_n)
    robot.reset_force_tracker(False)
    for _ in range(150):
        mujoco.mj_step(robot.model, robot.data)
    return aborts, round(peak_est, 1), round(peak_con, 1)


def _end_press_worker(job):
    (model_dir, strategy, plans_by_stance, slab_kind, friction, elliptic,
     along_cm, across_cm, yaw_deg, press_force, hold) = job

    # All strategies start by settling slab on Tray 1 in the first stance of their sequence
    seq = plans_by_stance[strategy]  # list of (stance_key, cfg_dict, layout)
    cur_key, cur_cfg_d, cur_lay = seq[0]
    cur_cfg = argparse.Namespace(**cur_cfg_d)
    wrist, _, cur_robot = _get_stance_robot(model_dir, cur_key, cur_cfg, slab_kind, friction, elliptic)
    place_slab_in_frame(cur_robot, cur_cfg, along_cm, across_cm, yaw_deg, mode="on_rails",
                        arm_pose=np.asarray(cur_lay["ready"], float))
    before = measure_slab_in_frame(cur_robot, cur_cfg)

    total_aborts = 0
    peak_est, peak_con = 0.0, 0.0
    stage_states = []

    for idx, (st_key, cfg_d, lay) in enumerate(seq):
        cfg = argparse.Namespace(**cfg_d)
        wrist_s, _, rob_s = _get_stance_robot(model_dir, st_key, cfg, slab_kind, friction, elliptic)
        if idx > 0:
            if measure_slab_in_frame(cur_robot, cur_cfg)["seated"]:
                break
            transfer_slab_state(cur_robot, cur_cfg, rob_s, cfg, np.asarray(lay["ready"], float))
            cur_robot, cur_cfg = rob_s, cfg
        ab, pe, pc = _run_custom_press(cur_robot, wrist_s, cur_cfg, lay, press_force, hold, stop_when_seated=True)
        total_aborts += ab
        peak_est = max(peak_est, pe)
        peak_con = max(peak_con, pc)
        st_m = measure_slab_in_frame(cur_robot, cur_cfg)
        stage_states.append({"stance": st_key, **st_m})

    after = measure_slab_in_frame(cur_robot, cur_cfg)
    return {
        "strategy": strategy,
        "start": {"along_cm": along_cm, "across_cm": across_cm, "yaw_deg": yaw_deg},
        "before": before,
        "after": after,
        "stages": stage_states,
        "seated": after["seated"],
        "max_edge_cm": after["max_edge_cm"],
        "end_max_cm": after["end_max_cm"],
        "aborts": total_aborts,
        "peak_est_force_n": peak_est,
        "peak_contact_force_n": peak_con,
    }


def cmd_end_press_map(args):
    t0 = time.perf_counter()
    f_sx, f_sy, f_yaw = stance_params("front_0", standoff=args.standoff)
    s30_sx, s30_sy, s30_yaw = stance_params("front_+30", standoff=args.standoff)
    s40_sx, s40_sy, s40_yaw = stance_params("front_+40", standoff=args.standoff)
    e_sx, e_sy, e_yaw = stance_params("end_right_tray1", standoff=args.standoff)

    cfg_front = make_stance_cfg(args.model_dir, standoff=f_sx, shift=f_sy, yaw_deg=f_yaw, overpress=args.overpress)
    cfg_s30 = make_stance_cfg(args.model_dir, standoff=s30_sx, shift=s30_sy, yaw_deg=s30_yaw, overpress=args.overpress)
    cfg_s40 = make_stance_cfg(args.model_dir, standoff=s40_sx, shift=s40_sy, yaw_deg=s40_yaw, overpress=args.overpress)
    cfg_end = make_stance_cfg(args.model_dir, standoff=e_sx, shift=e_sy, yaw_deg=e_yaw, overpress=args.overpress)

    # Press point layouts (tray-block local coords: x_local = rim + inward, y_local = -slab_along)
    rim = DIMS["rim_width"]
    front_pts = [(rim + 0.06, -a) for a in (0.12, 0.30, -0.12, -0.30)]
    # Sidestep +30 cm: near-edge points toward proud right end (+along) + inward=12cm at +55cm
    side30_pts = [
        (rim + 0.06, -0.45),
        (rim + 0.06, -0.55),
        (rim + 0.12, -0.55),
    ]
    # Sidestep +40 cm: reaches all the way to +60 cm tip at near edge + inward=12cm at +55cm
    side40_pts = [
        (rim + 0.06, -0.45),
        (rim + 0.06, -0.55),
        (rim + 0.06, -0.60),
        (rim + 0.12, -0.55),
    ]
    # Tray-end stance: full width across Tray 1 at along=+55cm (avoiding y=0 chest dead-zone at x=0.31)
    end_pts = [
        (0.09, -0.55),
        (0.20, -0.55),
        (0.42, -0.55),
        (0.53, -0.55),
    ]

    lay_front = plan_custom_press_points(args.model_dir, cfg_front, front_pts, overpress=args.overpress)
    lay_s30 = plan_custom_press_points(args.model_dir, cfg_s30, side30_pts, overpress=args.overpress)
    lay_s40 = plan_custom_press_points(args.model_dir, cfg_s40, side40_pts, overpress=args.overpress)
    lay_end = plan_custom_press_points(args.model_dir, cfg_end, end_pts, overpress=args.overpress)

    for label, lay in (("front_0", lay_front), ("front_+30", lay_s30), ("front_+40", lay_s40), ("end_right_tray1", lay_end)):
        if lay is None:
            raise RuntimeError(f"Failed to plan press layout for {label}")
        ok_s = [f"({s['x_local']*100:.0f},{s['along']*100:+.0f}):{s['bottom']*100:+.0f}cm"
                for s in lay["segments"] if s["ok"]]
        bad_s = [f"({s['x_local']*100:.0f},{s['along']*100:+.0f})" for s in lay["segments"] if not s["ok"]]
        print(f"Planned {label:16s}: ok={ok_s}  out={bad_s}", flush=True)

    plans_by_stance = {
        "front_only": [("front_0", vars(cfg_front), lay_front)],
        "front_then_side30": [
            ("front_0", vars(cfg_front), lay_front),
            ("front_+30", vars(cfg_s30), lay_s30),
        ],
        "front_then_side40": [
            ("front_0", vars(cfg_front), lay_front),
            ("front_+40", vars(cfg_s40), lay_s40),
        ],
        "side30_then_front": [
            ("front_+30", vars(cfg_s30), lay_s30),
            ("front_0", vars(cfg_front), lay_front),
        ],
        "front_then_tray_end": [
            ("front_0", vars(cfg_front), lay_front),
            ("end_right_tray1", vars(cfg_end), lay_end),
        ],
        "tray_end_then_front": [
            ("end_right_tray1", vars(cfg_end), lay_end),
            ("front_0", vars(cfg_front), lay_front),
        ],
    }
    strategies = args.strategies or list(plans_by_stance.keys())

    grid = [
        (a, c, y)
        for a in (2.0, 3.0, 4.0)
        for c in (-2.0, -1.0, 0.0)
        for y in (0.0, 2.0)
    ]

    all_out = {}
    workers = min(args.workers, 8, len(grid))
    print(f"\nPre-planned in {time.perf_counter() - t0:.1f}s. Running {len(strategies)} strategies x {len(grid)} cases "
          f"(slab={args.slab_model}, mu={args.friction}, F={args.press_force}N, sidestep={args.sidestep:+d}cm, workers={workers})",
          flush=True)

    for strat in strategies:
        ts = time.perf_counter()
        work = [
            (args.model_dir, strat, plans_by_stance, args.slab_model, args.friction, not args.pyramidal,
             a, c, y, args.press_force, args.hold)
            for a, c, y in grid
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(_end_press_worker, work))
        dt = time.perf_counter() - ts
        all_out[strat] = res
        seated_n = sum(1 for r in res if r["seated"])
        by_a = {
            a: f"{sum(1 for r in res if r['start']['along_cm'] == a and r['seated'])}/6"
            for a in (2.0, 3.0, 4.0)
        }
        med_e = float(np.median([r["end_max_cm"] for r in res]))
        ab = sum(r["aborts"] for r in res)
        print(f"\n=== {strat:20s} ({dt:4.1f}s): seated {seated_n:2d}/{len(res)} "
              f"[2cm:{by_a[2.0]} 3cm:{by_a[3.0]} 4cm:{by_a[4.0]}] med_end={med_e:+4.1f}cm aborts={ab} ===", flush=True)
        for r in res:
            s, af = r["start"], r["after"]
            print(f"  ({s['along_cm']:+4.1f},{s['across_cm']:+4.1f},{s['yaw_deg']:+2.0f}) -> "
                  f"{'SEATED' if r['seated'] else af['outcome']:14s} max={af['max_edge_cm']:+5.1f} "
                  f"(mid={af['mid_max_cm']:+4.1f} endR={af['right_end_max_cm']:+4.1f} endL={af['left_end_max_cm']:+4.1f}) "
                  f"along={af['along_cm']:+4.1f} F_con={r['peak_contact_force_n']:4.1f}", flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "command": "end-press-map",
            "slab_model": args.slab_model,
            "friction": args.friction,
            "sidestep_cm": args.sidestep,
            "press_force": args.press_force,
            "overpress": args.overpress,
            "results": all_out,
        }, indent=2))
        print(f"\nSaved -> {args.out}")


# ---- Subcommand 3: G2 End-to-End with Stance Switch

def _run_world_push(robot, body_obj, cfg, planned, push_force=25.0):
    import g1_arms as g
    import press

    ready = np.asarray(planned["ready"], float)
    player = g.Player(robot, body_obj, speed=cfg.speed)
    player.home = ready.copy()
    player.target = ready.copy()
    player.trail = [ready.copy()]
    player.weight = 1.0

    aborts = 0
    try:
        push_cfg = argparse.Namespace(**vars(cfg))
        push_cfg.push_force = push_force
        press.run_sweep(player, body_obj, push_cfg, planned)
    except g.Abort:
        aborts += 1
        try:
            player.target = player.robot.state()[0].copy()
            player.move([ready], label="push recover")
        except g.Abort:
            pass
    for _ in range(120):
        mujoco.mj_step(robot.model, robot.data)
    return aborts


def _e2e_stance_worker(job):
    import g1_arms as g
    import press

    (model_dir, plans, policy_path, slab_kind, friction, elliptic,
     kind, seed, along_cm, across_cm, yaw_deg, sweeps, press_force, hold,
     ready_tol, mode_name) = job

    cfg_f = argparse.Namespace(**plans["front_0"]["cfg"])
    lay_f = plans["front_0"]["press_layout"]
    ready_f = np.asarray(lay_f["ready"], float)

    wrist_f, hand_f, robot_f = _get_stance_robot(model_dir, "front_0", cfg_f, slab_kind, friction, elliptic)
    checker_f = _STANCE_ROBOTS.get(("checker", model_dir, "front_0"))
    if checker_f is None:
        checker_f = press.Checker(press.TrayScene(g.model_directory(model_dir), cfg_f), cfg_f)
        _STANCE_ROBOTS[("checker", model_dir, "front_0")] = checker_f

    policy = load_any_policy(policy_path)
    place_slab_in_frame(robot_f, cfg_f, along_cm, across_cm, yaw_deg, mode="on_rails", arm_pose=ready_f)
    before = measure_slab_in_frame(robot_f, cfg_f)

    def read_pose(rob, cfg):
        m = measure_slab_in_frame(rob, cfg)
        return m["along_cm"] / 100.0, m["across_cm"] / 100.0, float(np.radians(m["yaw_deg"]))

    # --- Phase 1: Front-stance policy alignment ---
    player = g.Player(robot_f, wrist_f, speed=cfg_f.speed)
    player.home = ready_f.copy()
    player.target = ready_f.copy()
    player.trail = [ready_f.copy()]
    player.weight = 1.0

    rng = np.random.default_rng(seed)
    align_aborts = 0
    press_aborts = 0
    sweeps_done = 0
    aligned = False
    switches = []
    peak_est, peak_con = 0.0, 0.0
    r_along, r_yaw, r_across = ready_tol

    prev_pose, last_act = None, np.zeros(4, dtype=np.float32)
    horizon_denom = 14.0 if policy.inputs == 12 else float(sweeps)
    for k in range(1, sweeps + 1):
        pose = read_pose(robot_f, cfg_f)
        st = measure_slab_in_frame(robot_f, cfg_f)
        if st["outcome"] == "off":
            break
        if st["seated"]:
            aligned = True
            break
        hist = (np.zeros(4), np.zeros(2), 0.0) if prev_pose is None else (
            last_act, np.array(pose[:2]) - np.array(prev_pose[:2]), pose[2] - prev_pose[2]
        )
        choice = decide_any(policy, *pose, sweeps_left=max(0.0, 1.0 - (k - 1) / horizon_denom),
                            confidence=1.0, history=hist,
                            ready_along=r_along, ready_yaw_deg=r_yaw, ready_across=r_across)
        if choice["press"]:
            aligned = True
            break
        sweeps_done += 1
        try:
            if choice["mode"] == "dual":
                planned = plan_dual_independent_sweep(hand_f, checker_f, cfg_f, lay_f, choice["sweeps"], rng)
            elif choice["mode"] == "bimanual":
                planned = press.plan_bimanual_sweep(hand_f, checker_f, cfg_f, lay_f, choice["sweep"][:5], rng)
            else:
                planned = press.plan_sweep(hand_f, checker_f, cfg_f, lay_f, choice["sweep"][:5], rng,
                                           on_top=choice["sweep"][5])
            if planned is not None:
                press.run_sweep(player, hand_f, cfg_f, planned)
        except g.Abort:
            align_aborts += 1
            try:
                player.target = player.robot.state()[0].copy()
                player.move([ready_f], label="recover")
            except g.Abort:
                break
        prev_pose, last_act = pose, np.asarray(choice["action"][:4], dtype=np.float32)

    after_align = measure_slab_in_frame(robot_f, cfg_f)
    if not aligned and after_align["outcome"] != "off":
        aligned = bool(
            after_align["seated"]
            or (abs(after_align["along_cm"]) <= r_along * 100.0
                and abs(after_align["yaw_deg"]) <= r_yaw
                and r_across[0] * 100.0 <= after_align["across_cm"] <= r_across[1] * 100.0)
        )

    cur_robot, cur_cfg = robot_f, cfg_f
    cur_state = after_align

    # --- Optional Phase 1b (end_push_and_tuck mode): if policy stalled at |along| > 4 cm, push from tray end ---
    if (mode_name == "front_endpush_sidestep"
            and cur_state["outcome"] != "off"
            and not cur_state["seated"]
            and abs(cur_state["along_cm"]) > 3.5
            and abs(cur_state["across_cm"]) <= 5.0
            and abs(cur_state["yaw_deg"]) <= 5.0):
        end_key = "end_right_tray1" if cur_state["along_cm"] > 0 else "end_left_tray1"
        cfg_e = argparse.Namespace(**plans[end_key]["cfg"])
        wrist_e, hand_e, rob_e = _get_stance_robot(model_dir, end_key, cfg_e, slab_kind, friction, elliptic)
        # Perform up to 2 lengthwise inward pushes from the proud short end
        for push_idx, push_plan in enumerate(plans[end_key]["pushes"]):
            if abs(cur_state["along_cm"]) <= 2.5 or cur_state["seated"] or cur_state["outcome"] == "off":
                break
            if push_idx == 0:
                transfer_slab_state(cur_robot, cur_cfg, rob_e, cfg_e, np.asarray(push_plan["ready"], float))
                cur_robot, cur_cfg = rob_e, cfg_e
                switches.append(end_key + ":push")
            press_aborts += _run_world_push(cur_robot, hand_e, cur_cfg, push_plan, push_force=30.0)
            cur_state = measure_slab_in_frame(cur_robot, cur_cfg)
        # After pushing inward, check if now within end-tuck press tolerance
        if (abs(cur_state["along_cm"]) <= r_along * 100.0
                and abs(cur_state["yaw_deg"]) <= r_yaw + 1.0
                and r_across[0] * 100.0 <= cur_state["across_cm"] <= r_across[1] * 100.0 + 1.0):
            aligned = True

    # --- Phase 2: Front finishing press ---
    seated_front_only = bool(cur_state["seated"])
    if aligned and cur_state["outcome"] != "off" and not cur_state["seated"]:
        if cur_robot is not robot_f:
            transfer_slab_state(cur_robot, cur_cfg, robot_f, cfg_f, ready_f)
            cur_robot, cur_cfg = robot_f, cfg_f
        ab, pe, pc = _run_custom_press(robot_f, wrist_f, cfg_f, lay_f, press_force, hold, stop_when_seated=True)
        press_aborts += ab
        peak_est = max(peak_est, pe)
        peak_con = max(peak_con, pc)
        cur_state = measure_slab_in_frame(robot_f, cfg_f)
        seated_front_only = bool(cur_state["seated"])

    # --- Phase 3: Stance-switch end tuck (if front press left an end proud) ---
    if (mode_name != "front_only"
            and cur_state["outcome"] != "off"
            and not cur_state["seated"]
            and cur_state["end_max_cm"] > SEATED_TOL_CM
            and abs(cur_state["along_cm"]) <= 5.5
            and abs(cur_state["across_cm"]) <= 5.0):
        # Pick the stance targeting the prouder end
        proud_right = cur_state["right_end_max_cm"] >= cur_state["left_end_max_cm"]
        if mode_name == "front_tray_end_tuck":
            tuck_key = "end_right_tray1" if proud_right else "end_left_tray1"
        else:
            tuck_key = "side_right" if proud_right else "side_left"
        cfg_t = argparse.Namespace(**plans[tuck_key]["cfg"])
        lay_t = plans[tuck_key]["press_layout"]
        wrist_t, _, rob_t = _get_stance_robot(model_dir, tuck_key, cfg_t, slab_kind, friction, elliptic)
        transfer_slab_state(cur_robot, cur_cfg, rob_t, cfg_t, np.asarray(lay_t["ready"], float))
        cur_robot, cur_cfg = rob_t, cfg_t
        switches.append(tuck_key)
        ab, pe, pc = _run_custom_press(cur_robot, wrist_t, cur_cfg, lay_t, press_force, hold, stop_when_seated=True)
        press_aborts += ab
        peak_est = max(peak_est, pe)
        peak_con = max(peak_con, pc)
        cur_state = measure_slab_in_frame(cur_robot, cur_cfg)

        # If one end tucked in and the near middle popped slightly, one more quick pass if needed
        if not cur_state["seated"] and cur_state["outcome"] == "in, one end up":
            other_proud_right = cur_state["right_end_max_cm"] >= cur_state["left_end_max_cm"]
            if other_proud_right != proud_right:
                tuck_key2 = ("end_right_tray1" if other_proud_right else "end_left_tray1") if mode_name == "front_tray_end_tuck" else ("side_right" if other_proud_right else "side_left")
                cfg_t2 = argparse.Namespace(**plans[tuck_key2]["cfg"])
                lay_t2 = plans[tuck_key2]["press_layout"]
                wrist_t2, _, rob_t2 = _get_stance_robot(model_dir, tuck_key2, cfg_t2, slab_kind, friction, elliptic)
                transfer_slab_state(cur_robot, cur_cfg, rob_t2, cfg_t2, np.asarray(lay_t2["ready"], float))
                cur_robot, cur_cfg = rob_t2, cfg_t2
                switches.append(tuck_key2)
                ab, pe, pc = _run_custom_press(cur_robot, wrist_t2, cur_cfg, lay_t2, press_force, hold, stop_when_seated=True)
                press_aborts += ab
                peak_est = max(peak_est, pe)
                peak_con = max(peak_con, pc)
                cur_state = measure_slab_in_frame(cur_robot, cur_cfg)

    return {
        "policy": Path(policy_path).name,
        "mode": mode_name,
        "kind": kind,
        "seed": seed,
        "start": {"along_cm": round(along_cm, 2), "across_cm": round(across_cm, 2), "yaw_deg": round(yaw_deg, 2)},
        "before": before,
        "after_align": after_align,
        "after": cur_state,
        "aligned": aligned,
        "seated_front_only": seated_front_only,
        "seated": cur_state["seated"],
        "switches": switches,
        "sweeps": sweeps_done,
        "align_aborts": align_aborts,
        "press_aborts": press_aborts,
        "peak_est_force_n": peak_est,
        "peak_contact_force_n": peak_con,
    }


def cmd_e2e_stance(args):
    t0 = time.perf_counter()
    rim = DIMS["rim_width"]
    s_cm = args.sidestep

    # Build and pre-plan all stance layouts ONCE in main process
    plans = {}
    # Front centered
    fx, fy, fyaw = stance_params("front_0", standoff=args.standoff)
    cfg_f = make_stance_cfg(args.model_dir, standoff=fx, shift=fy, yaw_deg=fyaw, overpress=args.overpress)
    lay_f = plan_custom_press_points(args.model_dir, cfg_f,
                                     [(rim + 0.06, -a) for a in (0.12, 0.30, -0.12, -0.30)],
                                     overpress=args.overpress)
    plans["front_0"] = {"cfg": vars(cfg_f), "press_layout": lay_f}

    # Right & left sidestep for end tuck
    for key, sign in (("side_right", +1), ("side_left", -1)):
        sx, sy, syaw = stance_params(f"front_{sign * s_cm:+d}", standoff=args.standoff)
        cfg_s = make_stance_cfg(args.model_dir, standoff=sx, shift=sy, yaw_deg=syaw, overpress=args.overpress)
        pts = [
            (rim + 0.06, -sign * 0.45),
            (rim + 0.06, -sign * 0.55),
            (rim + 0.06, -sign * 0.60),
            (rim + 0.12, -sign * 0.55),
        ]
        lay_s = plan_custom_press_points(args.model_dir, cfg_s, pts, overpress=args.overpress)
        plans[key] = {"cfg": vars(cfg_s), "press_layout": lay_s}

    # Right & left tray-end stances (both full-width end press AND inward lengthwise pushes!)
    for key, y_end_sign in (("end_right_tray1", -1.0), ("end_left_tray1", +1.0)):
        ex, ey, eyaw = stance_params(key, standoff=args.standoff)
        cfg_e = make_stance_cfg(args.model_dir, standoff=ex, shift=ey, yaw_deg=eyaw, overpress=args.overpress)
        pts = [
            (0.09, y_end_sign * 0.55),
            (0.20, y_end_sign * 0.55),
            (0.42, y_end_sign * 0.55),
            (0.53, y_end_sign * 0.55),
        ]
        lay_e = plan_custom_press_points(args.model_dir, cfg_e, pts, overpress=args.overpress)
        # Lengthwise inward pushes from short end along y=+-0.12 m (left & right arms, avoiding chest dead-zone)
        p1 = plan_world_linear_push(args.model_dir, cfg_e, (0.15, +0.12), (0.38, +0.12), height_above_rim=0.04,
                                    approach=0.18, side="left", use_hand=True, twist_deg=0.0)
        p2 = plan_world_linear_push(args.model_dir, cfg_e, (0.15, -0.12), (0.38, -0.12), height_above_rim=0.04,
                                    approach=0.18, side="right", use_hand=True, twist_deg=0.0)
        pushes = [p for p in (p1, p2) if p is not None]
        plans[key] = {"cfg": vars(cfg_e), "press_layout": lay_e, "pushes": pushes}
        print(f"Planned {key:16s}: press_ok={sum(s['ok'] for s in lay_e['segments'])}/{len(lay_e['segments'])}, "
              f"pushes={len(pushes)} (covered={[round(p['covered']*100, 1) for p in pushes]}cm)", flush=True)

    print(f"Pre-planned all stances in {time.perf_counter() - t0:.1f}s", flush=True)

    ready_tol = (args.ready_along / 100.0, args.ready_yaw, (args.ready_across[0] / 100.0, args.ready_across[1] / 100.0))
    kinds = ("toward", "diagonal", "along")
    start_bank = {k: sample_capped_starts(k, args.per_kind, seed=args.seed + i * 100) for i, k in enumerate(kinds)}

    all_results = {}
    for mode_name in args.modes:
        all_results[mode_name] = {}
        for ppath in args.policies:
            work = []
            for k in kinds:
                for idx, (a, c, y) in enumerate(start_bank[k]):
                    work.append((
                        args.model_dir, plans, str(ppath), args.slab_model, args.friction, not args.pyramidal,
                        k, args.seed + idx, a, c, y, args.sweeps, args.press_force, args.hold,
                        ready_tol, mode_name,
                    ))
            t1 = time.perf_counter()
            workers = min(args.workers, 8, len(work))
            print(f"\n=== G2 E2E [{mode_name}] {ppath.name} ({len(work)} starts, sidestep={s_cm:+d}cm, "
                  f"F={args.press_force}N, ready_along={args.ready_along}cm) ===", flush=True)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                res = list(pool.map(_e2e_stance_worker, work))
            dt = time.perf_counter() - t1
            all_results[mode_name][ppath.name] = res

            tot_al = sum(1 for r in res if r["aligned"])
            tot_fr = sum(1 for r in res if r["seated_front_only"])
            tot_st = sum(1 for r in res if r["seated"])
            tot_sw = sum(1 for r in res if r["switches"])
            print(f"Finished in {dt:.1f}s: aligned {tot_al}/{len(res)}, seated_front={tot_fr}/{len(res)}, "
                  f"seated_total={tot_st}/{len(res)} ({100*tot_st/len(res):.0f}%), stance_switches={tot_sw}")
            for k in kinds:
                sub = [r for r in res if r["kind"] == k]
                al = sum(1 for r in sub if r["aligned"])
                fr = sum(1 for r in sub if r["seated_front_only"])
                st = sum(1 for r in sub if r["seated"])
                sw = sum(1 for r in sub if r["switches"])
                ab_al = sum(r["align_aborts"] for r in sub)
                ab_pr = sum(r["press_aborts"] for r in sub)
                outs = Counter(r["after"]["outcome"] for r in sub)
                print(f"  {k:9s}: aligned {al}/{len(sub)}, front {fr}/{len(sub)}, total {st}/{len(sub)}, "
                      f"switches={sw}, aborts(al/pr)={ab_al}/{ab_pr}, outcomes={dict(outs)}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "command": "e2e-stance",
            "slab_model": args.slab_model,
            "friction": args.friction,
            "sidestep_cm": s_cm,
            "press_force": args.press_force,
            "ready_tol": {"along_cm": args.ready_along, "yaw_deg": args.ready_yaw, "across_cm": args.ready_across},
            "modes": args.modes,
            "results": all_results,
        }, indent=2))
        print(f"\nSaved -> {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--model-dir", default="../ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq")
        p.add_argument("--standoff", type=float, default=0.20)
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--out", type=Path)

    p_r = sub.add_parser("reach")
    add_common(p_r)

    p_m = sub.add_parser("end-press-map")
    add_common(p_m)
    p_m.add_argument("--slab-model", default="mix")
    p_m.add_argument("--friction", type=float, default=1.3)
    p_m.add_argument("--sidestep", type=int, default=35)
    p_m.add_argument("--press-force", type=float, default=20.0)
    p_m.add_argument("--overpress", type=float, default=0.02)
    p_m.add_argument("--hold", type=float, default=0.5)
    p_m.add_argument("--strategies", nargs="+")
    p_m.add_argument("--pyramidal", action="store_true")

    p_e = sub.add_parser("e2e-stance")
    add_common(p_e)
    p_e.add_argument("--policies", type=Path, nargs="+", required=True)
    p_e.add_argument("--slab-model", default="mix")
    p_e.add_argument("--friction", type=float, default=1.3)
    p_e.add_argument("--sidestep", type=int, default=35)
    p_e.add_argument("--press-force", type=float, default=20.0)
    p_e.add_argument("--overpress", type=float, default=0.02)
    p_e.add_argument("--hold", type=float, default=0.5)
    p_e.add_argument("--per-kind", type=int, default=6)
    p_e.add_argument("--sweeps", type=int, default=10)
    p_e.add_argument("--seed", type=int, default=200)
    p_e.add_argument("--ready-along", type=float, default=4.0)
    p_e.add_argument("--ready-yaw", type=float, default=2.0)
    p_e.add_argument("--ready-across", type=float, nargs=2, default=[-2.5, 0.5])
    p_e.add_argument("--modes", nargs="+",
                     default=["front_sidestep_tuck", "front_tray_end_tuck", "front_endpush_sidestep"])
    p_e.add_argument("--pyramidal", action="store_true")

    args = parser.parse_args()
    if args.cmd == "reach":
        cmd_reach(args)
    elif args.cmd == "end-press-map":
        cmd_end_press_map(args)
    elif args.cmd == "e2e-stance":
        cmd_e2e_stance(args)


if __name__ == "__main__":
    main()
